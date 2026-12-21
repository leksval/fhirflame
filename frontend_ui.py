import base64
from pathlib import Path
import os
os.environ.setdefault("GRADIO_ANALYTICS_ENABLED", "False")
import gradio as gr
from src.review_ui import REVIEW_SHORTCUTS, create_review_tab
from src.result_views import draft_summary, imaging_summary
from src.policy import allow_cloud
import pandas as pd
import time
import threading
import asyncio
import sys
import datetime
from src.heavy_workload_demo import ModalContainerScalingDemo, RealTimeBatchProcessor
from rate_limiter import rate_limiter, enforce_rate_limit, get_user_id_from_request

# Import dashboard functions from app.py to ensure proper integration
sys.path.append(os.path.dirname(__file__))
# Use dynamic import to avoid circular dependency issues
dashboard_state = None
add_file_to_dashboard = None
get_dashboard_status = None
get_processing_queue = None
get_dashboard_metrics = None
get_jobs_history = None

def _ensure_app_imports():
    """Dynamically import app functions to avoid circular dependencies"""
    global dashboard_state, add_file_to_dashboard, get_dashboard_status
    global get_processing_queue, get_dashboard_metrics, get_jobs_history
    
    if dashboard_state is None:
        try:
            from app import (
                dashboard_state as _dashboard_state,
                add_file_to_dashboard as _add_file_to_dashboard,
                get_dashboard_status as _get_dashboard_status,
                get_processing_queue as _get_processing_queue,
                get_dashboard_metrics as _get_dashboard_metrics,
                get_jobs_history as _get_jobs_history
            )
            dashboard_state = _dashboard_state
            add_file_to_dashboard = _add_file_to_dashboard
            get_dashboard_status = _get_dashboard_status
            get_processing_queue = _get_processing_queue
            get_dashboard_metrics = _get_dashboard_metrics
            get_jobs_history = _get_jobs_history
        except ImportError as e:
            print(f"Warning: Could not import dashboard functions: {e}")
            # Set fallback functions that return empty data
            dashboard_state = {"active_tasks": 0, "total_files": 0}
            add_file_to_dashboard = lambda *args, **kwargs: None
            get_dashboard_status = lambda: "📊 Dashboard not available"
            get_processing_queue = lambda: [["Status", "Not Available"]]
            get_dashboard_metrics = lambda: [["Metric", "Not Available"]]
            get_jobs_history = lambda: []

# Initialize demo components
heavy_workload_demo = ModalContainerScalingDemo()
batch_processor = RealTimeBatchProcessor()

# Global reference to dashboard function (set by create_medical_ui)
_add_file_to_dashboard = None

def is_modal_available():
    """Check if Modal environment is available"""
    try:
        import modal
        return True
    except ImportError:
        return False

def get_environment_name():
    """Get current deployment environment name"""
    if is_modal_available():
        return "Modal Cloud"
    else:
        return "Local/HuggingFace"

def create_text_processing_tab(process_text_only, cancel_current_task, get_dashboard_status,
                              dashboard_state, get_dashboard_metrics):
    """Create the text processing tab"""
    
    with gr.Tab("Text drafts", elem_id="ff-notes"):
        gr.Markdown("## Extract from text")
        gr.Markdown("Use a synthetic English note. Extracted mentions and optional model suggestions need review. Use Lab review for approved results.")
        
        with gr.Row():
            with gr.Column():
                text_input = gr.Textbox(
                    label="Synthetic note",
                    placeholder="Paste synthetic text here…",
                    lines=8
                )
                
                enable_fhir_text = gr.Checkbox(
                    label="Generate a draft R4 collection",
                    value=False
                )
                
                with gr.Row():
                    process_text_btn = gr.Button("Extract from text", variant="primary")
                    cancel_text_btn = gr.Button("Clear results", variant="secondary", visible=False)
            
            with gr.Column(elem_classes=["ff-results"]):
                text_status = gr.HTML('<p class="ff-result-message">Extract a note to review measurements and mentions.</p>', padding=False)
                
                with gr.Accordion("Extracted data · JSON", open=False):
                    extracted_entities = gr.JSON(label="Entities")
                
                with gr.Accordion("Draft R4 collection · JSON", open=False):
                    fhir_resources = gr.JSON(label="Unreviewed draft")
                    
        return {
            "text_input": text_input,
            "enable_fhir_text": enable_fhir_text,
            "process_text_btn": process_text_btn,
            "cancel_text_btn": cancel_text_btn,
            "text_status": text_status,
            "extracted_entities": extracted_entities,
            "fhir_resources": fhir_resources
        }

def create_document_upload_tab(process_file_only, cancel_current_task, get_dashboard_status,
                              dashboard_state, get_dashboard_metrics):
    """Create the document upload tab"""
    
    with gr.Tab("File drafts", elem_id="ff-files"):
        gr.Markdown("## Extract from a file")
        gr.Markdown("Check the text against the original. Local OCR uses Tesseract and scanned PDFs also need Poppler. Results are unreviewed.")
        gr.Markdown("PDF · DOCX · TXT · JPG · JPEG · PNG · GIF · BMP · WEBP · TIFF")
        
        with gr.Row():
            with gr.Column():
                file_input = gr.File(
                    label="Synthetic document",
                    file_types=[".pdf", ".docx", ".txt", ".jpg", ".jpeg", ".png", ".gif", ".bmp", ".webp", ".tiff", ".tif"]
                )
                
                enable_mistral_ocr = gr.Checkbox(
                    label="Use Mistral OCR",
                    value=False,
                    visible=allow_cloud() and bool(os.getenv("MISTRAL_API_KEY")),
                    info="Sends the file to Mistral for OCR. Use only synthetic documents."
                )
                
                enable_fhir_file = gr.Checkbox(
                    label="Generate a draft R4 collection",
                    value=False
                )
                
                with gr.Row():
                    process_file_btn = gr.Button("Extract from file", variant="primary")
                    cancel_file_btn = gr.Button("Clear results", variant="secondary", visible=False)
            
            with gr.Column(elem_classes=["ff-results"]):
                file_status = gr.HTML('<p class="ff-result-message">Extract a document to review measurements and mentions.</p>', padding=False)
                
                with gr.Accordion("Extracted data · JSON", open=False):
                    file_entities = gr.JSON(label="Entities")
                
                with gr.Accordion("Draft R4 collection · JSON", open=False):
                    file_fhir = gr.JSON(label="Unreviewed draft")
                    
        return {
            "file_input": file_input,
            "enable_mistral_ocr": enable_mistral_ocr,
            "enable_fhir_file": enable_fhir_file,
            "process_file_btn": process_file_btn,
            "cancel_file_btn": cancel_file_btn,
            "file_status": file_status,
            "file_entities": file_entities,
            "file_fhir": file_fhir
        }

def create_dicom_processing_tab(process_dicom_only, cancel_current_task, get_dashboard_status,
                               dashboard_state, get_dashboard_metrics):
    """Create the DICOM processing tab"""
    
    with gr.Tab("DICOM metadata", elem_id="ff-images"):
        gr.Markdown("## Inspect DICOM metadata")
        gr.Markdown("Read a synthetic DICOM header and inspect Patient and ImagingStudy resources. Images are not interpreted.")
        
        with gr.Row():
            with gr.Column():
                dicom_input = gr.File(
                    label="Synthetic DICOM file",
                    file_types=[".dcm", ".dicom"]
                )
                
                with gr.Row():
                    process_dicom_btn = gr.Button("Read metadata", variant="primary")
                    cancel_dicom_btn = gr.Button("Clear results", variant="secondary", visible=False)
            
            with gr.Column(elem_classes=["ff-results"]):
                dicom_status = gr.HTML('<p class="ff-result-message">Read a DICOM header to see the patient and study details.</p>', padding=False)
                
                with gr.Accordion("Source metadata · JSON", open=False):
                    dicom_analysis = gr.JSON(label="DICOM metadata")
                
                with gr.Accordion("R4 collection · JSON", open=False):
                    dicom_fhir = gr.JSON(label="Patient and ImagingStudy")
                    
        return {
            "dicom_input": dicom_input,
            "process_dicom_btn": process_dicom_btn,
            "cancel_dicom_btn": cancel_dicom_btn,
            "dicom_status": dicom_status,
            "dicom_analysis": dicom_analysis,
            "dicom_fhir": dicom_fhir
        }

def create_heavy_workload_tab():
    """Create the heavy workload demo tab"""
    
    with gr.Tab("Scaling simulation", elem_id="ff-scale"):
        if is_modal_available():
            # Demo title
            gr.Markdown("## Simulated container scaling")
            gr.Markdown("This simulation uses generated load and container metrics. It does not report live cloud capacity.")
            
            # Demo controls
            with gr.Row():
                with gr.Column():
                    gr.Markdown("### Demo Controls")
                    
                    container_table = gr.Dataframe(
                        headers=["Container ID", "Region", "Status", "Requests/sec", "Queue", "Processed", "Entities", "FHIR", "Uptime"],
                        datatype=["str", "str", "str", "str", "number", "number", "number", "number", "str"],
                        label="📊 Active Containers",
                        interactive=False
                    )
                    
                    with gr.Row():
                        start_demo_btn = gr.Button("Start simulation", variant="primary")
                        stop_demo_btn = gr.Button("Stop simulation", variant="secondary", visible=False)
                        refresh_btn = gr.Button("Refresh", variant="secondary", elem_classes=["ff-refresh"])
                    
                with gr.Column():
                    gr.Markdown("### Scaling Metrics")
                    
                    scaling_metrics = gr.Dataframe(
                        headers=["Metric", "Value"],
                        label="📈 Scaling Status",
                        interactive=False
                    )
                    
                    workload_chart = gr.Plot(label="📊 Workload & Scaling Chart")
            
            # Event handlers with button state management
            def start_demo_with_state():
                result = start_heavy_workload()
                return result + (gr.update(visible=True),)  # Show stop button
            
            def stop_demo_with_state():
                result = stop_heavy_workload()
                return result + (gr.update(visible=False),)  # Hide stop button
            
            start_demo_btn.click(
                fn=start_demo_with_state,
                outputs=[container_table, scaling_metrics, workload_chart, stop_demo_btn]
            )
            
            stop_demo_btn.click(
                fn=stop_demo_with_state,
                outputs=[container_table, scaling_metrics, workload_chart, stop_demo_btn]
            )
            
            refresh_btn.click(
                fn=refresh_demo_data,
                outputs=[container_table, scaling_metrics, workload_chart]
            )
            
        else:
            gr.Markdown("## ⚠️ Modal Environment Not Available")
            gr.Markdown("This demo requires Modal cloud environment to showcase container scaling.")
            gr.Markdown("Currently running in: **Local/HuggingFace Environment**")
            
            # Show static placeholder
            placeholder_data = [
                ["container-1", "us-east", "Simulated", "45", 12, 234, 1890, 45, "2h 34m"],
                ["container-2", "us-west", "Simulated", "67", 8, 456, 3245, 89, "1h 12m"],
                ["container-3", "eu-west", "Simulated", "23", 3, 123, 987, 23, "45m"]
            ]
            
            gr.Dataframe(
                value=placeholder_data,
                headers=["Container ID", "Region", "Status", "Requests/sec", "Queue", "Processed", "Entities", "FHIR", "Uptime"],
                label="📊 Demo Container Data (Simulated)",
                interactive=False
            )

def create_system_stats_tab(get_simple_agent_status):
    """Create the system stats tab"""
    
    with gr.Tab("System", elem_id="ff-system"):
        gr.Markdown("## System configuration")
        gr.Markdown("History covers text, file and DICOM jobs. Sample batches and lab review decisions stay separate.")
        
        with gr.Row():
            with gr.Column():
                gr.Markdown("### Available tools")
                
                agent_status_display = gr.HTML(
                    value=get_simple_agent_status()
                )
                
                with gr.Row():
                    refresh_status_btn = gr.Button(
                        "Refresh configuration", variant="secondary", elem_classes=["ff-refresh"]
                    )
                
                last_updated_display = gr.HTML(
                    value="<p><small>Last updated: Never</small></p>"
                )
            
            with gr.Column():
                gr.Markdown("### Saved processing jobs")
                
                processing_status = gr.HTML(
                    value="<p>Run a text, file or imaging job to view its status.</p>"
                )
                
                metrics_display = gr.DataFrame(
                    value=[["Total Files", 0], ["Success Rate", "0%"], ["Last Update", "None"]],
                    headers=["Metric", "Value"],
                    label="Metrics",
                    interactive=False
                )
                
                # Add processed jobs history
                gr.Markdown("### Recent jobs")
                jobs_history_display = gr.DataFrame(
                    value=[],
                    headers=["Submission", "Type", "Status", "Time"],
                    label="Processing jobs",
                    interactive=False,
                    column_widths=["38%", "22%", "23%", "17%"]
                )
                
                # Add database management section
                gr.Markdown("### Job history")
                with gr.Row():
                    clear_db_btn = gr.Button(
                        "Clear job history", variant="secondary", size="sm", elem_classes=["ff-clear"]
                    )
                    clear_status = gr.Markdown("", visible=False)
                
                def clear_database():
                    try:
                        # Import database functions
                        from database import clear_all_jobs
                        clear_all_jobs()
                        return gr.update(value="Job history cleared.", visible=True)
                    except Exception as e:
                        return gr.update(value=f"❌ Error clearing database: {e}", visible=True)
                
                clear_db_btn.click(
                    fn=clear_database,
                    outputs=clear_status
                )
                
    return {
        "agent_status_display": agent_status_display,
        "refresh_status_btn": refresh_status_btn,
        "last_updated_display": last_updated_display,
        "processing_status": processing_status,
        "metrics_display": metrics_display,
        "files_history": jobs_history_display
    }

def create_medical_ui(process_text_only, process_file_only, process_dicom_only,
                     cancel_current_task, get_dashboard_status, dashboard_state,
                     get_dashboard_metrics, get_simple_agent_status,
                     get_enhanced_codellama, add_file_to_dashboard):
    """Create the main medical interface with all tabs"""
    global _add_file_to_dashboard
    _add_file_to_dashboard = add_file_to_dashboard
    
    root = Path(__file__).parent
    logo = base64.b64encode((root / "fhirflame_logo_450x150.svg").read_bytes()).decode("ascii")
    theme = gr.themes.Soft(
        primary_hue="red", secondary_hue="zinc", neutral_hue="zinc",
        font=["Segoe UI", "system-ui", "sans-serif"], font_mono=["Consolas", "monospace"]
    ).set(
        block_shadow="none", block_shadow_dark="none", block_radius="9px",
        layout_gap="16px", block_label_padding="0",
        block_label_background_fill="transparent", block_label_background_fill_dark="transparent",
        block_label_text_color="#37373a", block_label_text_color_dark="#f4f4f5",
        block_info_text_color="#56565d", block_info_text_color_dark="#b9b9c1",
        block_background_fill_dark="#202023", body_background_fill_dark="#141416",
        block_border_color="#dcdce1", block_border_color_dark="#39393f",
        input_radius="7px", input_padding="10px 12px",
        input_border_width="1px", input_border_width_dark="1px",
        input_background_fill="#fafafb", input_background_fill_dark="#171719",
        input_background_fill_focus="#fff", input_background_fill_focus_dark="#171719",
        input_border_color="#cccdd2", input_border_color_dark="#47474e",
        input_border_color_hover="#888991", input_border_color_hover_dark="#75757f",
        input_border_color_focus="#b71c1c", input_border_color_focus_dark="#ff8989",
        input_shadow_focus="0 0 0 3px #b71c1c17", input_shadow_focus_dark="0 0 0 3px #ff89891f",
        button_transform_hover="none", button_transform_active="none",
        checkbox_background_color_selected="#b71c1c", checkbox_background_color_selected_dark="#b71c1c",
        checkbox_border_color_selected="#b71c1c", checkbox_border_color_selected_dark="#e35b5b",
        color_accent_soft="#fcecec", color_accent_soft_dark="#482429",
        body_background_fill="#f6f6f8", block_background_fill="#ffffff",
    )
    with gr.Blocks(
        title="FhirFlame · Document processing and FHIR R4",
        js=REVIEW_SHORTCUTS,
        theme=theme, css=(root / "static" / "workspace.css").read_text(encoding="utf-8")
    ) as demo:
        gr.HTML(f"""
        <header class="ff-header">
          <div class="ff-brand"><img src="data:image/svg+xml;base64,{logo}" alt="FhirFlame"></div>
          <div class="ff-title">Document workspace</div>
          <div class="ff-prototype">Prototype</div>
          <div class="ff-warning">
            <svg viewBox="0 0 24 24" aria-hidden="true"><circle cx="12" cy="12" r="9"/><path d="M12 11v5m0-9v.4"/></svg>
            Synthetic data only · No clinical use
          </div>
        </header>
        """, padding=False)
        access_password = gr.Textbox(
            label="Demo access password",
            placeholder="Enter the password you received",
            type="password",
            visible=False,
            info="Required only after your personal demo limit is reached.",
        )

        # Main tab container - all tabs at the same level
        with gr.Tabs(elem_id="ff-tabs"):
            
            create_review_tab(access_password)
            # Create all main tabs
            text_components = create_text_processing_tab(
                process_text_only, cancel_current_task, get_dashboard_status,
                dashboard_state, get_dashboard_metrics
            )
            
            file_components = create_document_upload_tab(
                process_file_only, cancel_current_task, get_dashboard_status,
                dashboard_state, get_dashboard_metrics
            )
            
            dicom_components = create_dicom_processing_tab(
                process_dicom_only, cancel_current_task, get_dashboard_status,
                dashboard_state, get_dashboard_metrics
            )
            
            # Heavy Workload Demo Tab
            if is_modal_available():
                create_heavy_workload_tab()
            
            # Batch Processing Demo Tab - Need to create dashboard components first
            with gr.Tab("Sample batch", elem_id="ff-batch"):
                # Dashboard function is already set globally in create_medical_ui
                
                gr.Markdown("## Sample batch")
                gr.Markdown("Run a batch of synthetic examples. Demo timings and counts may be simulated. Use Lab review to prepare a reviewed download.")
                
                with gr.Row():
                    with gr.Column():
                        gr.Markdown("### Batch Configuration")
                        
                        batch_size = gr.Slider(
                            minimum=5,
                            maximum=50,
                            step=5,
                            value=10,
                            label="Batch Size"
                        )
                        
                        processing_type = gr.Radio(
                            choices=["Clinical Notes Sample", "Lab Reports Sample", "Discharge Summaries Sample"],
                            value="Clinical Notes Sample",
                            label="Sample File Category"
                        )
                        
                        enable_live_updates = gr.Checkbox(
                            value=True,
                            label="Live Progress Updates"
                        )
                        
                        with gr.Row():
                            start_demo_btn = gr.Button("Start sample batch", variant="primary")
                            stop_demo_btn = gr.Button("Stop batch", visible=False)
                    
                    with gr.Column():
                        gr.Markdown("### Live Progress")
                        batch_status = gr.Markdown("Ready to start batch processing.")
                        
                        processing_log = gr.Textbox(
                            label="Processing Log",
                            lines=8,
                            interactive=False
                        )
                        
                        results_summary = gr.JSON(
                            label="Results Summary",
                            value=create_empty_results_summary()
                        )
                
                # Timer for real-time updates
                status_timer = gr.Timer(value=1.0, active=False)
                
                # Connect event handlers with button state management
                def start_processing_with_timer(
                    batch_size,
                    processing_type,
                    enable_live_updates,
                    access_password_value,
                    request: gr.Request,
                ):
                    user_id = get_user_id_from_request(request)
                    _ensure_app_imports()
                    result = start_live_processing(
                        batch_size,
                        processing_type,
                        enable_live_updates,
                        user_id=user_id,
                        access_password=access_password_value,
                    )
                    password_required = result[0].startswith("🔒")
                    started = bool(result[2])
                    return result + (gr.update(visible=started),
                                   gr.Timer(active=started),
                                   get_dashboard_status() if get_dashboard_status else "<p>Dashboard not available</p>",
                                   
                                   get_dashboard_metrics() if get_dashboard_metrics else [],
                                   gr.update(visible=password_required))
                
                def stop_processing_with_timer():
                    result = stop_processing()
                    # Get dashboard updates
                    
                    # Deactivate timer when processing stops
                    return result + (gr.update(visible=False), gr.Timer(active=False),
                                   get_dashboard_status() if get_dashboard_status else "<p>Dashboard not available</p>",
                                   
                                   get_dashboard_metrics() if get_dashboard_metrics else [])
            
            # System Dashboard Tab - at the far right (after Batch Processing)
            stats_components = create_system_stats_tab(get_simple_agent_status)
            
            # Get processing queue and metrics from stats for batch processing integration
            processing_status = stats_components["processing_status"]
            metrics_display = stats_components["metrics_display"]
            files_history_component = stats_components["files_history"]
            
            # Connect batch processing timer and buttons
            status_timer.tick(
                fn=poll_sample_batch,
                outputs=[batch_status, processing_log, results_summary, stop_demo_btn, status_timer],
                show_progress="hidden",
            )
            
            start_demo_btn.click(
                fn=start_processing_with_timer,
                inputs=[batch_size, processing_type, enable_live_updates, access_password],
                outputs=[batch_status, processing_log, results_summary, stop_demo_btn, status_timer,
                        processing_status, metrics_display, access_password]
            )
            
            stop_demo_btn.click(
                fn=stop_processing_with_timer,
                outputs=[batch_status, processing_log, stop_demo_btn, status_timer,
                        processing_status, metrics_display]
            )
        
        if rate_limiter.enabled:
            gr.Markdown(
                f"Demo limits · {rate_limiter.per_hour} requests per hour · {rate_limiter.per_day} per day · "
                f"{rate_limiter.batch_per_hour} batch runs per hour",
                elem_classes=["ff-caption", "ff-limits"],
            )

        # Enhanced event handlers with button state management
        def process_text_with_state(text_input, enable_fhir, access_password_value, request: gr.Request):
            # Ensure dashboard functions are available
            _ensure_app_imports()
            user_id = get_user_id_from_request(request)
            # Get core processing results (3 values)
            status, entities, fhir_resources = process_text_only(
                text_input,
                enable_fhir,
                user_id=user_id,
                access_password=access_password_value,
            )
            password_required = status.startswith("🔒")
            return (
                draft_summary(status, entities, fhir_resources, enable_fhir), entities, fhir_resources,
                get_dashboard_status(),                     # Dashboard status (1)
                get_dashboard_metrics(),                    # Dashboard metrics (1)
                get_jobs_history(),                         # Jobs history (1)
                gr.update(visible=not password_required),   # Clear results button state (1)
                gr.update(visible=password_required),       # Password field state (1)
            )

        def process_file_with_state(
            file_input,
            enable_mistral_ocr,
            enable_fhir,
            access_password_value,
            request: gr.Request,
        ):
            # Ensure dashboard functions are available
            _ensure_app_imports()
            user_id = get_user_id_from_request(request)
            # Get core processing results (3 values) - pass mistral_ocr parameter
            status, entities, fhir_resources = process_file_only(
                file_input,
                enable_mistral_ocr,
                enable_fhir,
                user_id=user_id,
                access_password=access_password_value,
            )
            password_required = status.startswith("🔒")
            return (
                draft_summary(status, entities, fhir_resources, enable_fhir, file_input), entities, fhir_resources,
                get_dashboard_status(),                     # Dashboard status (1)
                get_dashboard_metrics(),                    # Dashboard metrics (1)
                get_jobs_history(),                         # Jobs history (1)
                gr.update(visible=not password_required),   # Clear results button state (1)
                gr.update(visible=password_required),       # Password field state (1)
            )

        def process_dicom_with_state(dicom_input, access_password_value, request: gr.Request):
            # Ensure dashboard functions are available
            _ensure_app_imports()
            user_id = get_user_id_from_request(request)
            # Get core processing results (3 values)
            status, analysis, fhir_imaging = process_dicom_only(
                dicom_input,
                user_id=user_id,
                access_password=access_password_value,
            )
            password_required = status.startswith("🔒")
            return (
                imaging_summary(status, analysis, fhir_imaging), analysis, fhir_imaging,
                get_dashboard_status(),                     # Dashboard status (1)
                
                get_dashboard_metrics(),                    # Dashboard metrics (1)
                get_jobs_history(),                         # Jobs history (1)
                gr.update(visible=not password_required),   # Clear results button state (1)
                gr.update(visible=password_required),       # Password field state (1)
            )

        text_components["process_text_btn"].click(
            fn=process_text_with_state,
            inputs=[text_components["text_input"], text_components["enable_fhir_text"], access_password],
            outputs=[text_components["text_status"], text_components["extracted_entities"],
                    text_components["fhir_resources"], processing_status,
                    metrics_display, files_history_component, text_components["cancel_text_btn"],
                    access_password]
        )
        
        file_components["process_file_btn"].click(
            fn=process_file_with_state,
            inputs=[file_components["file_input"], file_components["enable_mistral_ocr"],
                    file_components["enable_fhir_file"], access_password],
            outputs=[file_components["file_status"], file_components["file_entities"],
                    file_components["file_fhir"], processing_status,
                    metrics_display, files_history_component, file_components["cancel_file_btn"],
                    access_password]
        )
        
        dicom_components["process_dicom_btn"].click(
            fn=process_dicom_with_state,
            inputs=[dicom_components["dicom_input"], access_password],
            outputs=[dicom_components["dicom_status"], dicom_components["dicom_analysis"],
                    dicom_components["dicom_fhir"], processing_status,
                    metrics_display, files_history_component, dicom_components["cancel_dicom_btn"],
                    access_password]
        )

        # Clear completed outputs without affecting other requests
        def cancel_text_task():
            # Return ready state and clear results
            ready_status = "Cleared. Ready for next text analysis."
            return ready_status, {}, {}, get_dashboard_status(), get_dashboard_metrics(), get_jobs_history(), gr.update(visible=False)

        def cancel_file_task():
            # Return ready state and clear results
            ready_status = "Cleared. Ready for next document upload."
            return ready_status, {}, {}, get_dashboard_status(), get_dashboard_metrics(), get_jobs_history(), gr.update(visible=False)

        def cancel_dicom_task():
            # Return ready state and clear results
            ready_status = "Cleared. Ready for next DICOM analysis."
            return ready_status, {}, {}, get_dashboard_status(), get_dashboard_metrics(), get_jobs_history(), gr.update(visible=False)
        
        text_components["cancel_text_btn"].click(
            fn=cancel_text_task,
            outputs=[text_components["text_status"], text_components["extracted_entities"],
                    text_components["fhir_resources"], processing_status,
                    metrics_display, files_history_component, text_components["cancel_text_btn"]]
        )
        
        file_components["cancel_file_btn"].click(
            fn=cancel_file_task,
            outputs=[file_components["file_status"], file_components["file_entities"],
                    file_components["file_fhir"], processing_status,
                    metrics_display, files_history_component, file_components["cancel_file_btn"]]
        )
        
        dicom_components["cancel_dicom_btn"].click(
            fn=cancel_dicom_task,
            outputs=[dicom_components["dicom_status"], dicom_components["dicom_analysis"],
                    dicom_components["dicom_fhir"], processing_status,
                    metrics_display, files_history_component, dicom_components["cancel_dicom_btn"]]
        )
        
        # Add refresh status button click handler
        def refresh_agent_status():
            """Refresh the agent status display"""
            import time
            status_html = get_simple_agent_status()
            timestamp = time.strftime("%Y-%m-%d %H:%M:%S")
            last_updated_html = f"<p><small>Last updated: {timestamp}</small></p>"
            return status_html, last_updated_html
        
        stats_components["refresh_status_btn"].click(
            fn=refresh_agent_status,
            outputs=[stats_components["agent_status_display"], stats_components["last_updated_display"]]
        )
    
    return demo

# Helper functions for demos
def start_heavy_workload():
    """Run the container scaling simulation."""
    import asyncio
    
    try:
        # Start the Modal container scaling demo
        result = asyncio.run(heavy_workload_demo.start_modal_scaling_demo())
        
        # Get initial container data
        containers = heavy_workload_demo.get_container_details()
        
        # Get scaling metrics
        stats = heavy_workload_demo.get_demo_statistics()
        metrics_data = [
            ["Demo Status", stats['demo_status']],
            ["Active Containers", stats['active_containers']],
            ["Requests/sec", stats['requests_per_second']],
            ["Total Processed", stats['total_requests_processed']],
            ["Scaling Strategy", stats['scaling_strategy']],
            ["Cost per Request", stats['cost_per_request']],
            ["Runtime", stats['total_runtime']]
        ]
        
        # Create basic workload chart data (placeholder for now)
        import plotly.graph_objects as go
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=[0, 1, 2], y=[1, 5, 15], mode='lines+markers', name='Containers'))
        fig.update_layout(title="Container Scaling Over Time", xaxis_title="Time (min)", yaxis_title="Container Count")
        
        return containers, metrics_data, fig
        
    except Exception as e:
        error_data = [["Error", f"Failed to start demo: {str(e)}"]]
        return [], error_data, None

def stop_heavy_workload():
    """Stop the heavy workload demo"""
    try:
        # Stop the Modal container scaling demo
        heavy_workload_demo.stop_demo()
        
        # Get final container data (should be empty or scaled down)
        containers = heavy_workload_demo.get_container_details()
        
        # Get final metrics
        stats = heavy_workload_demo.get_demo_statistics()
        metrics_data = [
            ["Demo Status", "Demo Stopped"],
            ["Active Containers", 0],
            ["Requests/sec", 0],
            ["Total Processed", stats['total_requests_processed']],
            ["Final Runtime", stats['total_runtime']],
            ["Cost per Request", stats['cost_per_request']]
        ]
        
        # Empty chart when stopped
        import plotly.graph_objects as go
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=[0], y=[0], mode='markers', name='Stopped'))
        fig.update_layout(title="Demo Stopped", xaxis_title="Time", yaxis_title="Containers")
        
        return containers, metrics_data, fig
        
    except Exception as e:
        error_data = [["Error", f"Failed to stop demo: {str(e)}"]]
        return [], error_data, None

def refresh_demo_data():
    """Refresh demo data with current container status"""
    try:
        # Get current container data
        containers = heavy_workload_demo.get_container_details()
        
        # Get current scaling metrics
        stats = heavy_workload_demo.get_demo_statistics()
        metrics_data = [
            ["Demo Status", stats['demo_status']],
            ["Active Containers", stats['active_containers']],
            ["Requests/sec", stats['requests_per_second']],
            ["Total Processed", stats['total_requests_processed']],
            ["Concurrent Requests", stats['concurrent_requests']],
            ["Scaling Strategy", stats['scaling_strategy']],
            ["Cost per Request", stats['cost_per_request']],
            ["Runtime", stats['total_runtime']]
        ]
        
        # Update workload chart with current data
        import plotly.graph_objects as go
        import time
        
        # Simulate time series data for demo
        current_time = time.time()
        times = [(current_time - 60 + i*10) for i in range(7)]  # Last 60 seconds
        container_counts = [1, 2, 5, 8, 12, 15, stats['active_containers']]
        
        fig = go.Figure()
        fig.add_trace(go.Scatter(
            x=times,
            y=container_counts,
            mode='lines+markers',
            name='Container Count',
            line=dict(color='#B71C1C', width=3)
        ))
        fig.update_layout(
            title="Modal Container Auto-Scaling",
            xaxis_title="Time",
            yaxis_title="Active Containers",
            showlegend=True
        )
        
        return containers, metrics_data, fig
        
    except Exception as e:
        error_data = [["Error", f"Failed to refresh: {str(e)}"]]
        return [], error_data, None

def start_live_processing(
    batch_size,
    processing_type,
    enable_live_updates,
    user_id=None,
    access_password=None,
):
    """Start the sample batch without adding simulated jobs to the saved history."""
    try:
        rate_limit_error = enforce_rate_limit(
            user_id, action="batch", access_password=access_password
        )
        if rate_limit_error:
            return rate_limit_error, "", {}

        # Update main dashboard too
        
        # Map sample file categories to workflow types (no OCR used)
        workflow_map = {
            "Clinical Notes Sample": "clinical_fhir",
            "Lab Reports Sample": "lab_entities",
            "Discharge Summaries Sample": "clinical_fhir"
        }
        
        workflow_type = workflow_map.get(processing_type, "clinical_fhir")
        
        # Start batch processing with real data (no OCR used)
        success = batch_processor.start_processing(
            workflow_type=workflow_type,
            batch_size=batch_size,
            progress_callback=None  # We'll check status periodically
        )
        
        if success:
            dashboard_state["last_update"] = f"Batch processing started: {batch_size} sample documents"
            
            status = f"🔄 **Processing Started**\nBatch Size: {batch_size}\nSample Category: {processing_type}\nWorkflow: {workflow_type}"
            log = f"Started processing {batch_size} {processing_type.lower()} using {workflow_type} workflow (no OCR)\n"
            results = {
                "total_documents": batch_size,
                "processed": 0,
                "entities_extracted": 0,
                "fhir_resources_generated": 0,
                "processing_time": "0s",
                "avg_time_per_doc": "0s"
            }
            return status, log, results
        else:
            return "❌ Failed to start processing - already running", "", {}
            
    except Exception as e:
        return f"❌ Error starting processing: {str(e)}", "", {}

def stop_processing():
    """Stop batch processing"""
    try:
        
        batch_processor.stop_processing()
        
        # Get final status
        final_status = batch_processor.get_status()
        
        
        current_time = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        
        if final_status["status"] == "completed":
            log = f"Processing completed: {final_status['processed']} documents in {final_status['total_time']:.2f}s\n"
            dashboard_state["last_update"] = f"Batch completed: {final_status['processed']} documents at {current_time}"
        else:
            log = "Processing stopped by user\n"
            dashboard_state["last_update"] = f"Batch stopped by user at {current_time}"
            
        return "⏹️ Processing stopped", log
        
    except Exception as e:
        return f"❌ Error stopping processing: {str(e)}", ""

def poll_sample_batch():
    """Each tab must receive its own final result before its timer stops."""
    status = batch_processor.get_status()
    active = status["status"] == "processing"
    return (*update_batch_status_realtime(status), gr.update(visible=active), gr.update(active=active))


def update_batch_status_realtime(status=None):
    """Render the synthetic run independently of the saved job history."""
    try:
        if status is None:
            status = batch_processor.get_status()
        if status["status"] == "ready":
            return "Ready to start batch processing.", "", create_empty_results_summary()

        elif status["status"] == "processing":
            processed_docs = status['processed']
            total_docs = status['total']

            # Calculate progress
            progress_percent = (processed_docs / total_docs) * 100

            # Create progress bar HTML
            progress_html = f"""
            <div style="margin: 10px 0;">
                <div style="background: var(--ff-hover); border-radius: 6px; overflow: hidden;">
                    <div style="background: #b71c1c;
                                height: 20px; width: {progress_percent}%;
                                display: flex; align-items: center; justify-content: center;
                                color: white; font-weight: bold;">
                        {progress_percent:.1f}%
                    </div>
                </div>
            </div>
            """

            # Enhanced status text
            current_step_desc = status.get('current_step_description', 'Processing...')
            status_text = f"""
            🔄 **Processing in Progress**
            {progress_html}
            **Document:** {processed_docs}/{total_docs}
            **Current Step:** {current_step_desc}
            **Elapsed:** {status['elapsed_time']:.1f}s
            **Estimated Remaining:** {status['estimated_remaining']:.1f}s
            """

            # Build clean processing log - remove duplicates and show only key milestones
            log_entries = []
            processing_log = status.get('processing_log', [])

            # Group log entries by document and show only completion status
            doc_status = {}
            for log_entry in processing_log:
                doc_num = log_entry.get('document', 0)
                step = log_entry.get('step', '')
                message = log_entry.get('message', '')

                # Only keep completion messages and avoid duplicates
                if 'completed' in step or 'Document' in message and 'completed' in message:
                    doc_status[doc_num] = f"📄 Doc {doc_num}: {message}"
                elif doc_num not in doc_status and ('processing' in step or 'Processing' in message):
                    doc_status[doc_num] = f"📄 Doc {doc_num}: Processing..."

            # Show last 6 documents progress
            recent_docs = sorted(doc_status.keys())[-6:]
            for doc_num in recent_docs:
                log_entries.append(doc_status[doc_num])

            log_text = "\n".join(log_entries) if log_entries else "Starting batch processing..."

            # Calculate metrics from results
            results = status.get('results', [])
            total_entities = sum(len(result.get('entities', [])) for result in results)
            total_fhir = sum(1 for result in results if result.get('fhir_bundle_generated', False))

            results_summary = {
                "total_documents": status['total'],
                "processed": status['processed'],
                "entities_extracted": total_entities,
                "fhir_resources_generated": total_fhir,
                "processing_time": f"{status['elapsed_time']:.1f}s",
                "avg_time_per_doc": f"{status['elapsed_time']/status['processed']:.1f}s" if status['processed'] > 0 else "0s",
                "documents_per_second": f"{status['processed']/status['elapsed_time']:.2f}" if status['elapsed_time'] > 0 else "0"
            }

            return status_text, log_text, results_summary

        elif status["status"] == "completed":
            # Keep sample results separate from saved text, file and imaging jobs.
            results = status.get('results', [])
            total_entities = sum(len(result.get('entities', [])) for result in results)
            total_fhir = sum(1 for result in results if result.get('fhir_bundle_generated', False))

            completion_text = (
                f"**Sample batch complete** · {status['processed']} of {status['total']} documents\n\n"
                f"Extracted mentions · {total_entities}  \nDraft bundles · {total_fhir}\n\n"
                "Sample counts and timings may be simulated. Saved job totals exclude this batch."
            )

            final_results = {
                "total_documents": status['total'],
                "processed": status['processed'],
                "entities_extracted": total_entities,
                "fhir_resources_generated": total_fhir,
                "processing_time": f"{status['total_time']:.1f}s",
                "avg_time_per_doc": f"{status['total_time']/status['processed']:.1f}s" if status["processed"] else "0s",
                "documents_per_second": f"{status['processed']/status['total_time']:.2f}" if status["total_time"] else "0"
            }

            return completion_text, "Sample batch finished.", final_results

        return f"Processing {status['status']}", status.get('message', ''), create_empty_results_summary()
    except Exception as e:
        return f"Status update error: {e}", "", create_empty_results_summary()

def create_empty_results_summary():
    """Create empty results summary"""
    return {
        "total_documents": 0,
        "processed": 0,
        "entities_extracted": 0,
        "fhir_resources_generated": 0,
        "processing_time": "0s",
        "avg_time_per_doc": "0s"
    }

def get_batch_processing_status():
    """Get current batch processing status with detailed step-by-step feedback"""
    try:
        status = batch_processor.get_status()
        
        if status["status"] == "ready":
            return "🔄 Ready to start batch processing", "", {
                "total_documents": 0,
                "processed": 0,
                "entities_extracted": 0,
                "fhir_resources_generated": 0,
                "processing_time": "0s",
                "avg_time_per_doc": "0s"
            }
            
        elif status["status"] == "processing":
            # Enhanced progress text with current step information
            current_step_desc = status.get('current_step_description', 'Processing...')
            progress_text = f"🔄 **Processing in Progress**\nProgress: {status['progress']:.1f}%\nDocument: {status['processed']}/{status['total']}\nCurrent Step: {current_step_desc}\nElapsed: {status['elapsed_time']:.1f}s\nEstimated remaining: {status['estimated_remaining']:.1f}s"
            
            # Build clean log with recent processing steps - avoid duplicates
            log_entries = []
            processing_log = status.get('processing_log', [])
            
            # Group by document to avoid duplicates
            doc_status = {}
            for log_entry in processing_log:
                doc_num = log_entry.get('document', 0)
                step = log_entry.get('step', '')
                message = log_entry.get('message', '')
                
                # Only keep meaningful completion messages
                if 'completed' in step or ('completed' in message and 'entities' in message):
                    doc_status[doc_num] = f"Doc {doc_num}: Completed"
                elif doc_num not in doc_status:
                    doc_status[doc_num] = f"Doc {doc_num}: Processing..."
            
            # Show last 5 documents
            recent_docs = sorted(doc_status.keys())[-5:]
            for doc_num in recent_docs:
                log_entries.append(doc_status[doc_num])
            
            log_text = "\n".join(log_entries) + "\n"
            
            # Calculate entities and FHIR from results so far
            results = status.get('results', [])
            total_entities = sum(len(result.get('entities', [])) for result in results)
            total_fhir = sum(1 for result in results if result.get('fhir_bundle_generated', False))
            
            results_summary = {
                "total_documents": status['total'],
                "processed": status['processed'],
                "entities_extracted": total_entities,
                "fhir_resources_generated": total_fhir,
                "processing_time": f"{status['elapsed_time']:.1f}s",
                "avg_time_per_doc": f"{status['elapsed_time']/status['processed']:.1f}s" if status['processed'] > 0 else "0s"
            }
            
            return progress_text, log_text, results_summary
            
        elif status["status"] == "cancelled":
            cancelled_text = f"⏹️ **Processing Cancelled**\nProcessed: {status['processed']}/{status['total']} ({status['progress']:.1f}%)\nElapsed time: {status['elapsed_time']:.1f}s"
            
            # Calculate partial results
            results = status.get('results', [])
            total_entities = sum(len(result.get('entities', [])) for result in results)
            total_fhir = sum(1 for result in results if result.get('fhir_bundle_generated', False))
            
            partial_results = {
                "total_documents": status['total'],
                "processed": status['processed'],
                "entities_extracted": total_entities,
                "fhir_resources_generated": total_fhir,
                "processing_time": f"{status['elapsed_time']:.1f}s",
                "avg_time_per_doc": f"{status['elapsed_time']/status['processed']:.1f}s" if status['processed'] > 0 else "0s"
            }
            
            log_cancelled = f"Processing cancelled by user after {status['elapsed_time']:.1f}s\nPartial results: {status['processed']} documents processed\nExtracted {total_entities} medical entities\nGenerated {total_fhir} draft bundles\n"
            
            return cancelled_text, log_cancelled, partial_results
            
        elif status["status"] == "completed":
            completed_text = f"✅ **Processing Complete!**\nTotal processed: {status['processed']}/{status['total']}\nTotal time: {status['total_time']:.2f}s"
            
            # Calculate final metrics
            results = status.get('results', [])
            total_entities = sum(len(result.get('entities', [])) for result in results)
            total_fhir = sum(1 for result in results if result.get('fhir_bundle_generated', False))
            
            final_results = {
                "total_documents": status['total'],
                "processed": status['processed'],
                "entities_extracted": total_entities,
                "fhir_resources_generated": total_fhir,
                "processing_time": f"{status['total_time']:.2f}s",
                "avg_time_per_doc": f"{status['total_time']/status['processed']:.2f}s" if status['processed'] > 0 else "0s"
            }
            
            log_final = f"✅ Batch processing completed successfully!\nProcessed {status['processed']} documents in {status['total_time']:.2f}s\nExtracted {total_entities} medical entities\nGenerated {total_fhir} draft bundles\nAverage processing time: {status['total_time']/status['processed']:.2f}s per document\n"
            
            return completed_text, log_final, final_results
            
    except Exception as e:
        return f"❌ Error getting status: {str(e)}", "", {}
