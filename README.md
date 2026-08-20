# Overview
A text summarization project built using the T5 (Text-to-Text Transfer Transformer) architecture. The project demonstrates text preprocessing, tokenization, sequence-to-sequence generation, Hugging Face model inference, and ONNX model deployment.

Text summarization converts a long piece of text into shorter version maintaining the context
This project is aimed towards summarizing scientific concepts into shorter form.

The project is build over finetuned T-5  Sequence-to-Sequence Small language model for abstractive text summarization.
T-5 Sequence model is available on Hugging face
Link:- https://huggingface.co/google-t5/t5-small

## Features

- T5-based text summarization
- Sequence-to-sequence text generation
- Hugging Face Transformers support
- Local model inference
- CPU inference support
- ONNX model support
- ONNX Runtime inference
- Python-based implementation
- Support for configurable text generation parameters


### Inference

**Input:**

```text
Artificial intelligence is a field of computer science that focuses
on creating systems capable of performing tasks that normally require
human intelligence. These tasks include learning, reasoning,
understanding language, recognizing images, and making decisions.
AI is now widely used in healthcare, finance, education, robotics,
and many other industries.
```

**Output:**

```text
Artificial intelligence is a field of computer science that focuses on creating systems capable of performing tasks that normally require human intelligence.
It focuses on creating systems capable of performing tasks like learning, reasoning, and making decisions.
AI is widely used in healthcare, education, robotics, and many other industries.
```

## Notebook

The repository currently contains the Jupyter Notebook used to train and experiment with the T5 summarization model.

The notebook covers:

- Data preparation
- Text preprocessing
- Tokenization
- T5 model setup
- Model training
- Model evaluation
- Text summarization
- Saving the trained model

### After Training

After completing the training process, the trained model and tokenizer can be saved in the **Hugging Face format**.

The saved model folder will contain files such as:

```text
t5_summarization/
│
├── config.json
├── model.safetensors
├── tokenizer.json
├── tokenizer_config.json
├── special_tokens_map.json
└── ...
```

The saved Hugging Face model can then be loaded locally using:

```python
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM

model_path = "t5_summarization"

tokenizer = AutoTokenizer.from_pretrained(model_path)
model = AutoModelForSeq2SeqLM.from_pretrained(model_path)
```

The trained model can then be used for inference without retraining.

### ONNX Export

The trained model can also be exported to **ONNX** format for more portable inference.

The ONNX export may produce:

```text
summarizeronnx/
│
├── t5_summarizer.onnx
└── t5_summarizer.onnx.data
```

The ONNX model can then be used with **ONNX Runtime** for inference.



## For Inference

After training and saving the model in Hugging Face format, it can be loaded locally for summarization without training again.

```python
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM

model_path = "t5_summarization"

tokenizer = AutoTokenizer.from_pretrained(model_path)
model = AutoModelForSeq2SeqLM.from_pretrained(model_path)

text = """
Artificial intelligence is a field of computer science that focuses
on creating systems capable of performing tasks that normally require
human intelligence.
"""

inputs = tokenizer(
    text,
    return_tensors="pt",
    max_length=512,
    truncation=True
)

outputs = model.generate(
    **inputs,
    max_length=100,
    min_length=20,
    num_beams=4
)

summary = tokenizer.decode(
    outputs[0],
    skip_special_tokens=True
)

print(summary)
```

## Limitations

- The model has a limited maximum input sequence length.
- Very long documents may need to be split into smaller chunks.
- The generated summary may sometimes miss important details.
- The model may occasionally change or incorrectly interpret information from the input.
- Summarization quality depends on the training data and model configuration.
- CPU inference can be slower for longer inputs.
- The model may not perform equally well on text from different domains.

