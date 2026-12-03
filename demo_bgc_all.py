import gradio as gr

from demo_bgc_flat import init_local_bgc_flat_pipeline
from demo_bgc_hier import init_local_bgc_hierarchical
from demo_components import DemoInput, DemoOutput


if __name__ == "__main__":
    hier_pipeline = init_local_bgc_hierarchical()

    flat_pipeline = init_local_bgc_flat_pipeline()

    with gr.Blocks() as demo:
        demo_input = DemoInput()
        with gr.Row():
            hier_output = DemoOutput(hier_pipeline)
            flat_output = DemoOutput(flat_pipeline)
        hier_output.connect(demo_input)
        flat_output.connect(demo_input)

    demo.launch()
