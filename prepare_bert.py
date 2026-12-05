import logging

import torch
from transformers import BertConfig, BertForSequenceClassification, BertTokenizer

from args import HBGLTrainingArguments
from config import BertForSeq2SeqConfig
from hierarchy import LabelMapper
import ghle
from modeling import BertForSequenceToSequence, BertForSequenceToSequenceWithPseudoMask
from prepare import distributed_barrier_wrapper

logger = logging.getLogger(__name__)

def get_model_and_tokenizer(args: HBGLTrainingArguments):
    return distributed_barrier_wrapper(args, _get_model_and_tokenizer)

def _get_model_and_tokenizer(args: HBGLTrainingArguments):
    tokenizer: BertTokenizer = BertTokenizer.from_pretrained(
        args.tokenizer_name if args.tokenizer_name else args.model_name_or_path,
        do_lower_case=True, cache_dir=args.cache_dir if args.cache_dir else None)
    assert isinstance(tokenizer.mask_token_id, int)
    assert isinstance(tokenizer.sep_token_id, int)

    if args.add_vocab_file:
        label_mapper = LabelMapper.load(args.add_vocab_file)
        label_tokens = [token.lower() for token in label_mapper.get_all_tokens()]

        model_config = BertConfig.from_pretrained(
            args.config_name if args.config_name else args.model_name_or_path,
            cache_dir=args.cache_dir if args.cache_dir else None,
            num_labels=len(label_tokens),
            problem_type="multi_label_classification"
        )
        config = model_config
    
        logger.info("Model config for seq2seq: %s", str(config))

        model: BertForSequenceClassification = BertForSequenceClassification.from_pretrained(
            args.model_name_or_path, config=config,
            cache_dir=args.cache_dir if args.cache_dir else None)
        text_vocab_size = model.config.vocab_size

        tokenizer.add_tokens(label_tokens)

    else:
        raise NotImplementedError("How to know the number of labels then?")

    return model, tokenizer, text_vocab_size

def _get_tokenizer(args: HBGLTrainingArguments):
    tokenizer: BertTokenizer = BertTokenizer.from_pretrained(
        args.tokenizer_name if args.tokenizer_name else args.model_name_or_path,
        do_lower_case=True, cache_dir=args.cache_dir if args.cache_dir else None)

    if args.add_vocab_file:
        label_mapper = LabelMapper.load(args.add_vocab_file)
        tokenizer.add_tokens([token.lower() for token in label_mapper.get_all_tokens()])

    return tokenizer

def get_tokenizer(args: HBGLTrainingArguments):
    return distributed_barrier_wrapper(args, _get_tokenizer)

def init_label_name_from_averaging(
        args: HBGLTrainingArguments,
        tokenizer: BertTokenizer,
        model: BertForSequenceToSequence
):
    assert isinstance(tokenizer.pad_token_id, int)
    
    label_mapper = LabelMapper.load(args.add_vocab_file)
    label_name_tensors = []
    max_l = -1

    for label in label_mapper.get_all_labels():
            # When using BERT, lk should be lower()
        current_label_names = tokenizer.encode(label.lower(), add_special_tokens=False)
        label_name_tensors.append(current_label_names)
        max_l = max(len(current_label_names), max_l)
    label_name_tensors = torch.tensor([i + [tokenizer.pad_token_id] * (max_l - len(i)) for i in label_name_tensors], dtype=torch.long)

    with torch.no_grad():
        init_label_emb = model.bert.embeddings.word_embeddings(label_name_tensors)
        label_mask = label_name_tensors != tokenizer.pad_token_id
        init_label_emb = (label_mask.unsqueeze(-1) * init_label_emb).sum(1)
    return init_label_emb
