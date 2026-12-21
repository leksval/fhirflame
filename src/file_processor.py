"""
Local Processor for FhirFlame Development
Core logic with optional Mistral API OCR and multimodal fallbacks
"""

import asyncio
import os
import io
import base64
from typing import List
from .monitoring import monitor
from .policy import allow_cloud
from pathlib import Path

# PDF and Image Processing
try:
    from pdf2image import convert_from_bytes
    from PIL import Image
    import PyPDF2
    PDF_PROCESSING_AVAILABLE = True
except ImportError:
    PDF_PROCESSING_AVAILABLE = False

class LocalProcessor:
    """Local processor with optional external fallbacks"""
    
    def __init__(self):
        self.use_mistral_fallback = os.getenv("USE_MISTRAL_FALLBACK", "false").lower() == "true"
        self.use_multimodal_fallback = os.getenv("USE_MULTIMODAL_FALLBACK", "false").lower() == "true"
        self.mistral_api_key = os.getenv("MISTRAL_API_KEY")
        
    async def process_document(self, document_bytes, user_id, filename):
        from .codellama_processor import assemble_result
        import time

        started = time.monotonic()
        text = await self._extract_text_with_fallback(document_bytes, filename)
        result = assemble_result(text, "clinical_note", True, True, {"extraction_method": "local"},
                                 "rules", None, None, started)
        return {**result, "status": "success", "processing_mode": "local",
                "filename": filename, "processed_by": user_id, "text_length": len(text),
                "entities_found": result["extraction_results"]["entities_found"],
                "extracted_text": text}

    async def read_text(self, data, filename, use_mistral=False):
        if use_mistral:
            if not allow_cloud() or not self.mistral_api_key:
                raise ValueError("Cloud OCR requires explicit cloud opt-in and a Mistral key.")
            return await self._extract_with_mistral(data), "mistral_api"
        return await self._extract_text_with_fallback(data, filename), "local"

    async def _extract_text_with_fallback(self, document_bytes, filename):
        from pdf2image.exceptions import PDFInfoNotInstalledError
        from pytesseract import TesseractNotFoundError

        try:
            text = await asyncio.to_thread(self._read_local, document_bytes, filename)
        except TesseractNotFoundError as exc:
            raise ValueError("This scan needs Tesseract. Install it or use a PDF with selectable text.") from exc
        except PDFInfoNotInstalledError as exc:
            raise ValueError("This scanned PDF needs Poppler. Install it or use a PDF with selectable text.") from exc
        if not text.strip():
            raise ValueError("No readable text in this document.")
        return text

    @staticmethod
    def _read_local(data, filename):
        suffix = Path(filename).suffix.lower()
        if suffix == ".txt":
            return data.decode("utf-8-sig")
        if suffix == ".docx":
            from docx import Document
            document = Document(io.BytesIO(data))
            lines = [p.text for p in document.paragraphs]
            for table in document.tables:
                lines.extend(" ".join(c.text for c in row.cells) for row in table.rows)
            return "\n".join(lines)
        if suffix == ".doc":
            raise ValueError("Convert legacy DOC files to DOCX or PDF.")
        import pytesseract
        if suffix == ".pdf" or data.startswith(b"%PDF"):
            pages = []
            for n, page in enumerate(PyPDF2.PdfReader(io.BytesIO(data)).pages, 1):
                content = page.extract_text() or ""
                if not content.strip():
                    image = convert_from_bytes(data, dpi=250, first_page=n, last_page=n)[0]
                    content = pytesseract.image_to_string(image)
                if not content.strip():
                    raise ValueError(f"No readable text on page {n}.")
                pages.append(f"[PAGE {n}]\n{content}")
            return "\n".join(pages)
        from PIL import ImageSequence
        with Image.open(io.BytesIO(data)) as image:
            return "\n".join(pytesseract.image_to_string(frame) for frame in ImageSequence.Iterator(image))

    def _convert_pdf_to_images(self, pdf_bytes: bytes) -> List[bytes]:
        """Convert PDF to list of image bytes for Mistral vision processing"""
        if not PDF_PROCESSING_AVAILABLE:
            raise Exception("PDF processing libraries not available. Install pdf2image, Pillow, and PyPDF2.")
        
        try:
            # Convert PDF pages to PIL Images
            monitor.log_event("pdf_conversion_debug", {
                "step": "starting_pdf_conversion",
                "pdf_size": len(pdf_bytes)
            })
            
            # Convert PDF to images (300 DPI for good OCR quality)
            images = convert_from_bytes(pdf_bytes, dpi=300, fmt='PNG')
            
            monitor.log_event("pdf_conversion_debug", {
                "step": "pdf_converted_to_images",
                "page_count": len(images),
                "image_sizes": [(img.width, img.height) for img in images]
            })
            
            # Convert PIL Images to bytes
            image_bytes_list = []
            for i, img in enumerate(images):
                # Convert to RGB if necessary (for JPEG compatibility)
                if img.mode != 'RGB':
                    img = img.convert('RGB')
                
                # Save as high-quality JPEG bytes
                img_byte_arr = io.BytesIO()
                img.save(img_byte_arr, format='JPEG', quality=95)
                img_bytes = img_byte_arr.getvalue()
                image_bytes_list.append(img_bytes)
                
                monitor.log_event("pdf_conversion_debug", {
                    "step": f"page_{i+1}_converted",
                    "page_size": len(img_bytes),
                    "dimensions": f"{img.width}x{img.height}"
                })
            
            monitor.log_event("pdf_conversion_success", {
                "total_pages": len(image_bytes_list),
                "total_size": sum(len(img_bytes) for img_bytes in image_bytes_list)
            })
            
            return image_bytes_list
            
        except Exception as e:
            monitor.log_event("pdf_conversion_error", {
                "error": str(e),
                "error_type": type(e).__name__
            })
            raise Exception(f"PDF to image conversion failed: {str(e)}")

    async def _extract_with_mistral(self, document_bytes: bytes) -> str:
        if not allow_cloud():
            raise ValueError("Cloud OCR disabled.")
        """Extract text using Mistral OCR API - using proper document understanding endpoint"""
        import httpx
        
        # 🔍 DEBUGGING: Log entry to Mistral OCR function
        monitor.log_event("mistral_ocr_start", {
            "document_size": len(document_bytes),
            "api_key_present": bool(self.mistral_api_key),
            "api_key_format": f"sk-...{self.mistral_api_key[-4:]}" if self.mistral_api_key else "none"
        })
        
        # Detect file type and extension
        def detect_file_info(data: bytes) -> tuple[str, str]:
            if data.startswith(b'%PDF'):
                return "application/pdf", ".pdf"
            elif data.startswith(b'\xff\xd8\xff'):  # JPEG
                return "image/jpeg", ".jpg"
            elif data.startswith(b'\x89PNG\r\n\x1a\n'):  # PNG
                return "image/png", ".png"
            elif data.startswith(b'GIF87a') or data.startswith(b'GIF89a'):  # GIF
                return "image/gif", ".gif"
            elif data.startswith(b'BM'):  # BMP
                return "image/bmp", ".bmp"
            elif data.startswith(b'RIFF') and b'WEBP' in data[:12]:  # WEBP
                return "image/webp", ".webp"
            elif data.startswith(b'II*\x00') or data.startswith(b'MM\x00*'):  # TIFF
                return "image/tiff", ".tiff"
            elif data.startswith(b'\xd0\xcf\x11\xe0\xa1\xb1\x1a\xe1'):  # DOC (OLE2)
                return "application/msword", ".doc"
            elif data.startswith(b'PK\x03\x04') and b'word/' in data[:1000]:  # DOCX
                return "application/vnd.openxmlformats-officedocument.wordprocessingml.document", ".docx"
            else:
                return "application/pdf", ".pdf"
        
        mime_type, file_ext = detect_file_info(document_bytes)
        
        # 🔍 DEBUGGING: Log document analysis
        monitor.log_event("mistral_ocr_debug", {
            "step": "document_analysis",
            "mime_type": mime_type,
            "file_extension": file_ext,
            "document_size": len(document_bytes),
            "document_start": document_bytes[:100].hex()[:50] + "..." if len(document_bytes) > 50 else document_bytes.hex()
        })
        
        try:
            # 🔍 DEBUGGING: Log exact HTTP request details
            monitor.log_event("mistral_http_debug", {
                "step": "preparing_http_client",
                "api_endpoint": "https://api.mistral.ai/v1/chat/completions",
                "api_key_prefix": f"{self.mistral_api_key[:8]}..." if self.mistral_api_key else "none",
                "timeout": 180.0,
                "client_config": "httpx.AsyncClient() with default settings"
            })
            
            async with httpx.AsyncClient() as client:
                
                # Handle PDF conversion to images
                if mime_type == "application/pdf":
                    monitor.log_event("mistral_ocr_debug", {
                        "step": "pdf_detected_converting_to_images",
                        "pdf_size": len(document_bytes)
                    })
                    
                    # Convert PDF to images
                    try:
                        image_bytes_list = self._convert_pdf_to_images(document_bytes)
                        monitor.log_event("mistral_ocr_debug", {
                            "step": "pdf_conversion_success",
                            "page_count": len(image_bytes_list)
                        })
                    except Exception as pdf_error:
                        monitor.log_event("mistral_ocr_debug", {
                            "step": "pdf_conversion_failed",
                            "error": str(pdf_error)
                        })
                        raise Exception(f"PDF conversion failed: {str(pdf_error)}")
                    
                    # Process each page and combine results
                    all_extracted_text = []
                    
                    for page_num, image_bytes in enumerate(image_bytes_list, 1):
                        monitor.log_event("mistral_ocr_debug", {
                            "step": f"processing_page_{page_num}",
                            "image_size": len(image_bytes)
                        })
                        
                        # Convert image to base64
                        b64_data = base64.b64encode(image_bytes).decode()
                        
                        # 🔍 DEBUGGING: Log exact HTTP request details
                        request_payload = {
                            "model": "pixtral-12b-2409",
                            "messages": [
                                {
                                    "role": "user",
                                    "content": [
                                        {
                                            "type": "text",
                                            "text": f"""You are a strict OCR text extraction tool. Your job is to extract ONLY the actual text that appears in this image - nothing more, nothing less.
        
        CRITICAL RULES:
        - Extract ONLY text that is actually visible in the image
        - Do NOT generate, invent, or create any content
        - Do NOT add examples or sample data
        - Do NOT fill in missing information
        - If the image contains minimal text, return minimal text
        - If the image is blank or contains no medical content, return what you actually see
        
        For page {page_num}, extract exactly what text appears in this image:"""
                                        },
                                        {
                                            "type": "image_url",
                                            "image_url": {
                                                "url": f"data:image/jpeg;base64,{b64_data[:50]}..."  # Truncated for logging
                                            }
                                        }
                                    ]
                                }
                            ],
                            "max_tokens": 8000,
                            "temperature": 0.0
                        }
                        
                        monitor.log_event("mistral_http_request_start", {
                            "step": f"sending_request_page_{page_num}",
                            "url": "https://api.mistral.ai/v1/chat/completions",
                            "method": "POST",
                            "headers_count": 2,
                            "payload_size": len(str(request_payload)),
                            "b64_data_size": len(b64_data),
                            "timeout": min(300.0, 60.0 + (len(b64_data) / 100000)),  # Dynamic timeout: 60s base + 1s per 100KB
                            "estimated_timeout": min(300.0, 60.0 + (len(b64_data) / 100000))
                        })
                        
                        # Calculate dynamic timeout based on image size
                        dynamic_timeout = min(300.0, 60.0 + (len(b64_data) / 100000))  # Max 5 minutes
                        
                        
                        # API call for this page with dynamic timeout
                        response = await client.post(
                            "https://api.mistral.ai/v1/chat/completions",
                            headers={
                                "Authorization": f"Bearer {self.mistral_api_key}",
                                "Content-Type": "application/json"
                            },
                            json={
                                "model": "pixtral-12b-2409",
                                "messages": [
                                    {
                                        "role": "user",
                                        "content": [
                                            {
                                                "type": "text",
                                                "text": f"""You are a strict OCR text extraction tool. Your job is to extract ONLY the actual text that appears in this image - nothing more, nothing less.
        
        CRITICAL RULES:
        - Extract ONLY text that is actually visible in the image
        - Do NOT generate, invent, or create any content
        - Do NOT add examples or sample data
        - Do NOT fill in missing information
        - If the image contains minimal text, return minimal text
        - If the image is blank or contains no medical content, return what you actually see
        
        For page {page_num}, extract exactly what text appears in this image:"""
                                            },
                                            {
                                                "type": "image_url",
                                                "image_url": {
                                                    "url": f"data:image/jpeg;base64,{b64_data}"
                                                }
                                            }
                                        ]
                                    }
                                ],
                                "max_tokens": 8000,
                                "temperature": 0.0
                            },
                            timeout=dynamic_timeout
                        )
                        
                        monitor.log_event("mistral_http_response_received", {
                            "step": f"response_page_{page_num}",
                            "status_code": response.status_code,
                            "response_size": len(response.content),
                            "headers": dict(response.headers),
                            "elapsed_seconds": response.elapsed.total_seconds() if hasattr(response, 'elapsed') else "unknown"
                        })
                        
                        # Process response for this page
                        monitor.log_event("mistral_ocr_debug", {
                            "step": f"page_{page_num}_api_response",
                            "status_code": response.status_code
                        })
                        
                        if response.status_code == 200:
                            result = response.json()
                            if 'choices' in result and len(result['choices']) > 0:
                                message = result['choices'][0].get('message', {})
                                page_text = message.get('content', '').strip()
                                if page_text:
                                    cleaned_text = self._clean_ocr_text(page_text)
                                    all_extracted_text.append(f"[PAGE {page_num}]\n{cleaned_text}")
                                    
                                    monitor.log_event("mistral_ocr_debug", {
                                        "step": f"page_{page_num}_extracted",
                                        "text_length": len(cleaned_text)
                                    })
                        else:
                            monitor.log_event("mistral_ocr_debug", {
                                "step": f"page_{page_num}_api_error",
                                "status_code": response.status_code,
                                "error": response.text
                            })
                            # Continue with other pages even if one fails
                    
                    # Combine all pages
                    if all_extracted_text:
                        combined_text = "\n\n".join(all_extracted_text)
                        monitor.log_event("mistral_ocr_success", {
                            "mime_type": mime_type,
                            "total_pages": len(image_bytes_list),
                            "pages_processed": len(all_extracted_text),
                            "total_text_length": len(combined_text)
                        })
                        return f"[MISTRAL PDF PROCESSED - {len(image_bytes_list)} pages]\n\n{combined_text}"
                    else:
                        raise Exception("No text extracted from any PDF pages")
                
                else:
                    # Handle non-PDF documents (images) - original logic
                    b64_data = base64.b64encode(document_bytes).decode()
                    b64_preview = b64_data[:100] + "..." if len(b64_data) > 100 else b64_data
                    
                    monitor.log_event("mistral_ocr_debug", {
                        "step": "api_call_preparation",
                        "b64_data_length": len(b64_data),
                        "b64_preview": b64_preview,
                        "api_endpoint": "https://api.mistral.ai/v1/chat/completions",
                        "model": "pixtral-12b-2409"
                    })
                    
                    # Calculate dynamic timeout based on image size
                    dynamic_timeout = min(300.0, 60.0 + (len(b64_data) / 100000))  # Max 5 minutes
                    
                    monitor.log_event("mistral_http_request_start", {
                        "step": "sending_request_image",
                        "url": "https://api.mistral.ai/v1/chat/completions",
                        "method": "POST",
                        "mime_type": mime_type,
                        "b64_data_size": len(b64_data),
                        "timeout": dynamic_timeout,
                        "estimated_timeout": dynamic_timeout
                    })
                    
                    
                    response = await client.post(
                        "https://api.mistral.ai/v1/chat/completions",
                        headers={
                            "Authorization": f"Bearer {self.mistral_api_key}",
                            "Content-Type": "application/json"
                        },
                        json={
                            "model": "pixtral-12b-2409",
                            "messages": [
                                {
                                    "role": "user",
                                    "content": [
                                        {
                                            "type": "text",
                                            "text": """You are a strict OCR text extraction tool. Your job is to extract ONLY the actual text that appears in this image - nothing more, nothing less.

CRITICAL RULES:
- Extract ONLY text that is actually visible in the image
- Do NOT generate, invent, or create any content
- Do NOT add examples or sample data
- Do NOT fill in missing information
- If the image contains minimal text, return minimal text
- If the image is blank or contains no medical content, return what you actually see

Extract exactly what text appears in this image:"""
                                        },
                                        {
                                            "type": "image_url",
                                            "image_url": {
                                                "url": f"data:{mime_type};base64,{b64_data}"
                                            }
                                        }
                                    ]
                                }
                            ],
                            "max_tokens": 8000,
                            "temperature": 0.0
                        },
                        timeout=dynamic_timeout
                    )
                    
                    monitor.log_event("mistral_http_response_received", {
                        "step": "response_image",
                        "status_code": response.status_code,
                        "response_size": len(response.content),
                        "headers": dict(response.headers),
                        "elapsed_seconds": response.elapsed.total_seconds() if hasattr(response, 'elapsed') else "unknown"
                    })
                
                # 🔍 DEBUGGING: Log API response
                monitor.log_event("mistral_ocr_debug", {
                    "step": "api_response_received",
                    "status_code": response.status_code,
                    "response_headers": dict(response.headers),
                    "response_size": len(response.content),
                    "response_preview": response.text[:500] + "..." if len(response.text) > 500 else response.text
                })
                
                if response.status_code == 200:
                    result = response.json()
                    
                    # 🔍 DEBUGGING: Log successful response parsing
                    monitor.log_event("mistral_ocr_debug", {
                        "step": "response_parsing_success",
                        "result_keys": list(result.keys()) if isinstance(result, dict) else "not_dict",
                        "choices_count": len(result.get("choices", [])) if isinstance(result, dict) else 0
                    })
                    
                    # Log successful API response
                    monitor.log_event("mistral_api_success", {
                        "status_code": response.status_code,
                        "response_format": "valid"
                    })
                    
                    # Extract text from Mistral chat completion response
                    if 'choices' in result and len(result['choices']) > 0:
                        message = result['choices'][0].get('message', {})
                        extracted_text = message.get('content', '').strip()
                        
                        # Log OCR quality
                        monitor.log_event("mistral_response_has_content", {
                            "has_content": len(extracted_text) > 0,
                            "text_length": len(extracted_text)
                        })
                        
                        if extracted_text:
                            # Clean up the response - remove any OCR processing artifacts
                            cleaned_text = self._clean_ocr_text(extracted_text)
                            
                            # Log cleaned text quality
                            monitor.log_event("mistral_cleaned_text_substantial", {
                                "substantial": len(cleaned_text) > 20,
                                "text_length": len(cleaned_text)
                            })
                            
                            # Log successful OCR metrics
                            monitor.log_event("mistral_ocr_success", {
                                "mime_type": mime_type,
                                "raw_length": len(extracted_text),
                                "cleaned_length": len(cleaned_text),
                                "cleaning_ratio": len(cleaned_text) / len(extracted_text) if extracted_text else 0
                            })
                            
                            return f"[MISTRAL DOCUMENT AI PROCESSED - {mime_type}]\n\n{cleaned_text}"
                        else:
                            monitor.log_event("mistral_ocr_not_empty", {
                                "empty_response": True,
                                "mime_type": mime_type
                            })
                            monitor.log_event("mistral_ocr_empty_response", {"mime_type": mime_type})
                            raise Exception("Mistral OCR returned empty text content")
                    else:
                        monitor.log_event("mistral_response_format_valid", {
                            "format_valid": False,
                            "response_keys": list(result.keys()) if isinstance(result, dict) else "not_dict"
                        })
                        monitor.log_event("mistral_ocr_invalid_response", {"response": result})
                        raise Exception("Invalid response format from Mistral OCR API")
                        
                else:
                    # Handle API errors with detailed logging
                    error_msg = f"Mistral OCR API failed with status {response.status_code}"
                    try:
                        error_details = response.json()
                        error_msg += f": {error_details.get('message', 'Unknown error')}"
                        
                        # Log specific error types for debugging
                        if response.status_code == 401:
                            monitor.log_event("mistral_auth_error", {"error": "Invalid API key"})
                            error_msg = "Mistral OCR authentication failed - check API key"
                        elif response.status_code == 429:
                            monitor.log_event("mistral_rate_limit", {"error": "Rate limit exceeded"})
                            error_msg = "Mistral OCR rate limit exceeded - try again later"
                        elif response.status_code == 413:
                            monitor.log_event("mistral_file_too_large", {"mime_type": mime_type})
                            error_msg = "Document too large for Mistral OCR processing"
                        else:
                            monitor.log_event("mistral_api_error", {
                                "status_code": response.status_code,
                                "error": error_details
                            })
                            
                    except Exception:
                        error_text = response.text
                        error_msg += f": {error_text}"
                        monitor.log_event("mistral_unknown_error", {
                            "status_code": response.status_code,
                            "response": error_text
                        })
                    
                    raise Exception(error_msg)
                    
        except Exception as e:
            # 🔍 DEBUGGING: Log exception details
            monitor.log_event("mistral_ocr_debug", {
                "step": "exception_caught",
                "exception_type": type(e).__name__,
                "exception_message": str(e),
                "exception_details": {
                    "args": e.args if hasattr(e, 'args') else "no_args",
                    "traceback_summary": f"{type(e).__name__}: {str(e)}"
                }
            })
            
            # Re-raise with context for better debugging
            raise Exception(f"Mistral OCR processing failed: {str(e)}")
    
    def _clean_ocr_text(self, text: str) -> str:
        """Clean up OCR text output for medical documents"""
        # Remove common OCR artifacts while preserving medical formatting
        cleaned = text.strip()
        
        # Remove any instruction responses or commentary
        lines = cleaned.split('\n')
        cleaned_lines = []
        
        skip_patterns = [
            "here is the extracted text",
            "the extracted text is:",
            "extracted text:",
            "text content:",
            "document content:",
        ]
        
        for line in lines:
            line_lower = line.lower().strip()
            should_skip = any(pattern in line_lower for pattern in skip_patterns)
            
            if not should_skip and line.strip():
                cleaned_lines.append(line)
        
        return '\n'.join(cleaned_lines)
    

local_processor = LocalProcessor()
