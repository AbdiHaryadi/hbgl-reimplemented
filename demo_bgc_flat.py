import gradio as gr

from demo_components import DemoInput, DemoOutput
from pipeline import HBGLPipeline, HBGLPipelineArguments


def init_local_bgc_flat_pipeline():
    pipeline = HBGLPipeline(
        args=HBGLPipelineArguments(
            tokenizer_name="bert-base-uncased",
            max_seq_length=500,
            max_tgt_length=5, # Depth maximum + 1
            add_vocab_file="data/bgc-flat/label_map.pkl",
            hierarchy_path="data/bgc-flat/bgc.taxonomy",
        ),
        model_path="models/bgc-flat/ckpt-82500"
    )
    return pipeline

if __name__ == "__main__":
    pipeline = init_local_bgc_flat_pipeline()
    with gr.Blocks() as demo:
        demo_input = DemoInput()
        demo_output = DemoOutput(pipeline)
        demo_output.connect(demo_input)
    demo.launch()
