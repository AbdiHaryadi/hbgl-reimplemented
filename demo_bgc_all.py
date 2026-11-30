from pathlib import Path

import gradio as gr

from demo_components import DemoInput, DemoOutput
from download import download_model, load_pipeline
from pipeline import HBGLPipeline, HBGLPipelineArguments


if __name__ == "__main__":
    hier_pipeline = HBGLPipeline(
        args=HBGLPipelineArguments(
            tokenizer_name="bert-base-uncased",
            max_seq_length=500,
            max_tgt_length=5, # Depth maximum + 1
            add_vocab_file="data/bgc/label_map.pkl",
            hierarchy_path="data/bgc/bgc.taxonomy",
        ),
        model_path="models/bgc/ckpt-96000"
    )
    load_pipeline(
        model_path="models/bgc/ckpt-96000",
        max_seq_length=500,
        max_tgt_length=5,  # Depth maximum + 1
        label_map_path="data/bgc/label_map.pkl",
        hierarchy_path="data/bgc/bgc.taxonomy",
    )

    flat_model_dir = Path("downloads/hbgl-bgc-flat")
    download_model(
        repo_id="abdiharyadi/hbgl-bgc-flat",
        model_name="bgc",
        checkpoint_number=67500,
        local_dir=flat_model_dir
    )
    flat_pipeline = load_pipeline(
        model_path=str(flat_model_dir / "models/bgc/ckpt-67500"),
        max_seq_length=500,
        max_tgt_length=5,  # Depth maximum + 1
        label_map_path=str(flat_model_dir / "label_map.pkl"),
        hierarchy_path=str(flat_model_dir / "bgc.taxonomy"),
    )

    with gr.Blocks() as demo:
        demo_input = DemoInput()
        with gr.Row():
            hier_output = DemoOutput(hier_pipeline)
            flat_output = DemoOutput(flat_pipeline)
        hier_output.connect(demo_input)
        flat_output.connect(demo_input)

    demo.launch()
