import gradio as gr
import numpy as np
import pandas as pd

from pipeline import HBGLPipeline, HBGLPipelineOutput

def list_to_set_text(x: list[str]):
    if len(x) > 0:
        return "{" + ", ".join(x) + "}"
    else:
        return "∅"

def format_for_summary(output: HBGLPipelineOutput | None):
    if output is None:
        return ""

    result = output.predictions
    named_traces = output.valid_named_traces
    
    result_text = list_to_set_text(result)
    named_traces_text = "\n".join([
        f"Tingkat {level_index + 1}: " + list_to_set_text(trace)
        for level_index, trace in enumerate(named_traces)
    ])
    return result_text + "\n\n" + named_traces_text

def visualize_agrad(output: HBGLPipelineOutput | None, level: int, is_global_scale: bool):
    if output is None:
        return []
    
    tokens = output.tokens
    agrads_result = output.agrads
    level_index = level - 1
    if is_global_scale:
        abs_std = np.abs(np.asarray([y for x in agrads_result for y in x])).std()
    else:
        abs_std = np.abs(np.asarray(agrads_result[level_index])).std()
    
    if abs_std != 0:
        scores = np.tanh(np.asarray(agrads_result[level_index]) / abs_std)
    else:
        scores = np.tanh(np.asarray(agrads_result[level_index]))

    try:
        highlighted_text_output = (
            [("[CLS]", float(scores[0]))]
            + [(t, float(a)) for t, a in zip(tokens, scores[1:1+len(tokens)], strict=True)]
            + [("[SEP]", float(scores[1+len(tokens)]))]
            + [(f"[u{prev_level_index + 1}]", scores[2+len(tokens)+prev_level_index]) for prev_level_index in range(level_index)]
            + [(f"[MASK]", float(scores[2+len(tokens)+level_index]))]
        )
    except ValueError:
        raise gr.Error("Cannot zip tokens and scores, possibly because of unequal length. .-.")

    return highlighted_text_output

def show_prediction_per_level(output: HBGLPipelineOutput | None, level: int):
    level_index = level - 1
    if output is None:
        named_traces = []
    else:
        valid_named_traces = output.valid_named_traces
        if len(valid_named_traces) <= level_index:
            named_traces = []
        else:
            named_traces = valid_named_traces[level_index]
    return list_to_set_text(named_traces)

class DemoInput:
    def __init__(self):
        with gr.Column():
            self.text = gr.Textbox(label="Teks")
            self.predict_button = gr.Button("Prediksi")

class DemoProcess:
    def __init__(self, pipeline: HBGLPipeline):
        self.pipeline = pipeline
        self.output_state = gr.State(None)

    def connect(self, input_component: DemoInput):
        gr.on(
            triggers=[input_component.text.submit,
                      input_component.predict_button.click],
            fn=self.predict,
            inputs=input_component.text,
            outputs=[self.output_state]
        )

    def predict(self, text: str):
        return self.pipeline.new_forward([text]).index_access(0)

    def get_output_state(self):
        return self.output_state

class DemoOutput:
    def __init__(self, pipeline: HBGLPipeline):
        self.max_tgt_length = pipeline.max_tgt_length
        self.process = DemoProcess(pipeline)
        input_state = self.process.get_output_state()

        with gr.Column():
            prediction_result = gr.Textbox(
                label="Hasil Prediksi Keseluruhan",
                value=format_for_summary(None)
            )
            with gr.Row():
                level_slider = gr.Slider(
                    minimum=1, maximum=5, step=1, value=1, label="Tingkat"
                )
                level_prediction_result = gr.Textbox(label="Hasil Prediksi Spesifik Tingkat", value=list_to_set_text([]))

            highlighted_text = gr.HighlightedText(label="AGrad (sorotan)", value=[])
            is_global_scale = gr.Checkbox(label="Skala warna global", value=False)
            dataframe = gr.DataFrame(label="AGrad (rincian)", value=self.get_default_dataframe())

        gr.on(
            triggers=[input_state.change, level_slider.change, is_global_scale.change],
            fn=visualize_agrad, inputs=[input_state, level_slider, is_global_scale],
            outputs=highlighted_text
        )
        gr.on(
            triggers=[input_state.change],
            fn=self.show_dataframe, inputs=[input_state], outputs=dataframe
        )
        gr.on(
            triggers=[input_state.change, level_slider.change],
            fn=show_prediction_per_level, inputs=[input_state, level_slider], outputs=level_prediction_result
        )
        gr.on(
            triggers=[input_state.change],
            fn=format_for_summary, inputs=[input_state], outputs=prediction_result
        )

    def show_dataframe(self, output: HBGLPipelineOutput | None):
        if output is None:
            return self.get_default_dataframe()
        
        tokens = output.tokens
        agrads_result = output.agrads
        
        # agrads_result: list[list[float]], but list[float] is in Tensor.
        rows = []
        for token in ["[CLS]"] + tokens + ["[SEP]"]:
            token_index = len(rows)
            rows.append({"token": token} | {
                f"agrad_{level_index + 1}": agrads[token_index].item()
                for level_index, agrads in enumerate(agrads_result)
            })

        return pd.DataFrame(rows)

    def get_default_dataframe(self):
        return pd.DataFrame(columns=["token"] + [
            f"agrad_{level_index + 1}" for level_index in range(self.max_tgt_length)
        ])

    def connect(self, input_component: DemoInput):
        self.process.connect(input_component)
