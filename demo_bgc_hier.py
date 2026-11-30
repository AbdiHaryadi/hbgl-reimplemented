import gradio as gr

from demo_components import DemoInput, DemoOutput
from pipeline import HBGLPipeline, HBGLPipelineArguments


if __name__ == "__main__":
    pipeline = HBGLPipeline(
        args=HBGLPipelineArguments(
            tokenizer_name="bert-base-uncased",
            max_seq_length=500,
            max_tgt_length=5, # Depth maximum + 1
            add_vocab_file="data/bgc/label_map.pkl",
            hierarchy_path="data/bgc/bgc.taxonomy",
        ),
        model_path="models/bgc/ckpt-96000"
    )
    with gr.Blocks() as demo:
        demo_input = DemoInput(pipeline)
        DemoOutput(
            input_state=demo_input.get_output_state(),
            max_tgt_length=pipeline.max_tgt_length,
        )
    demo.launch()
