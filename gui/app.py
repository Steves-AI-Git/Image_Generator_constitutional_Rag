"""Gradio interface for image generation with prompt input and display area."""

from __future__ import annotations

from typing import Any

import gradio as gr


_PIPELINE: Any = None


def _get_pipeline():
    """Lazy-load pipeline on first generation."""
    global _PIPELINE
    if _PIPELINE is None:
        from pipeline import ImageGeneratorPipeline
        _PIPELINE = ImageGeneratorPipeline(model_id="stabilityai/stable-diffusion-xl-base-1.0")
    return _PIPELINE


def generate(prompt: str) -> tuple[Any, str]:
    """Generate image from prompt. Returns (image, scores_text)."""
    if not prompt or not prompt.strip():
        return None, "Enter a prompt to generate an image."

    try:
        pipeline = _get_pipeline()
        result = pipeline.generate(prompt, validate_before=True)

        image = result.get("image")

        scores_text_parts = []

        validation = result.get("validation")
        if validation:
            if not validation.get("valid"):
                scores_text_parts.append("Validation failed: " + ", ".join(validation.get("violations", [])))
            elif validation.get("warnings"):
                scores_text_parts.append("Warnings: " + ", ".join(validation.get("warnings", [])))

        scores = result.get("scores")
        if scores:
            overall = scores.get("overall")
            if overall is not None:
                scores_text_parts.append(f"Overall compliance: {overall:.2f}")
            failed = scores.get("failed_articles", [])
            if failed:
                scores_text_parts.append(f"Failed articles: {', '.join(failed)}")

        retrieval = result.get("retrieval")
        if retrieval:
            scores_text_parts.append(f"Canon priority: {retrieval.get('canon_priority', 'N/A')}")

        scores_text = "\n".join(scores_text_parts) if scores_text_parts else "Generation complete."

        return image, scores_text

    except Exception as e:
        import traceback
        err_msg = f"Error: {str(e)}\n\nDetails:\n{traceback.format_exc()}"
        return None, err_msg


ACCESSIBILITY_SCRIPT = """<script>
(function(){
var n=0;
function fix(){
  document.querySelectorAll('input:not([type="hidden"]):not([type="submit"]):not([type="button"]),textarea,input[type="file"]').forEach(function(inp){
    if(!inp.id){inp.id='field-'+n;n++;} if(!inp.name)inp.name=inp.id;
  });
  document.querySelectorAll('label[for],label[for=""]').forEach(function(lbl){
    var f=lbl.getAttribute('for');
    if(!f||f==='FORM_ELEMENT'||!document.getElementById(f)){
      var p=lbl.closest('[class*="block"],section,[class*="container"]');
      var t=p?p.querySelector('input:not([type="hidden"]),textarea,input[type="file"]'):null;
      if(t&&t.id)lbl.setAttribute('for',t.id);else lbl.removeAttribute('for');
    }
  });
}
function init(){fix();new MutationObserver(fix).observe(document.documentElement,{childList:true,subtree:true});setInterval(fix,1000);}
document.readyState==='loading'?document.addEventListener('DOMContentLoaded',init):init();
})();
</script>"""


def create_interface() -> gr.Blocks:
    """Create Gradio interface with prompt input and display area."""
    with gr.Blocks(title="Image Generator", head=ACCESSIBILITY_SCRIPT, theme=gr.themes.Soft()) as demo:
        gr.Markdown("# Image Generator — Constitutional + RAG")
        with gr.Row():
            with gr.Column(scale=1):
                prompt_input = gr.Textbox(
                    label="Prompt",
                    placeholder="Describe the image you want to generate...",
                    lines=3,
                    elem_id="prompt-input",
                )
                generate_btn = gr.Button("Generate", variant="primary", elem_id="generate-btn")
            with gr.Column(scale=2):
                image_output = gr.Image(label="Generated Image", type="pil", elem_id="image-output")
                scores_output = gr.Textbox(label="Scores", lines=5, interactive=False, elem_id="scores-output")
        generate_btn.click(fn=generate, inputs=[prompt_input], outputs=[image_output, scores_output])
    return demo


def launch(share: bool = False, server_port: int = 7860) -> None:
    """Launch the Gradio app."""
    demo = create_interface()

    if share:
        demo.launch(share=True, server_port=server_port)
        return

    from fastapi import FastAPI
    from fastapi.responses import JSONResponse, RedirectResponse

    app = FastAPI()

    @app.get("/")
    def root():
        return RedirectResponse(url="/app")

    @app.get("/.well-known/appspecific/com.chrome.devtools.json")
    def chrome_devtools() -> JSONResponse:
        return JSONResponse({})

    @app.get("/manifest.json")
    def manifest() -> JSONResponse:
        return JSONResponse({
            "name": "Image Generator",
            "short_name": "ImageGen",
            "display": "standalone",
            "start_url": "/app",
        })

    app = gr.mount_gradio_app(app, demo, path="/app")

    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=server_port)
