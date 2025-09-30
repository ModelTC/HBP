import torch
import json
import copy
import numpy as np
from llm.utils.general.registry_factory import PARSER_REGISTRY, AUGMENTATION_REGISTRY
from .utils import pad_tensor


class NLPCompose:
    def __init__(self, transforms):
        self.transforms = transforms

    def __call__(self, data):
        for t in self.transforms:
            data = t(data)
        return data


@PARSER_REGISTRY.register('pretrain_bin')
class PretrainBinParser(object):
    def __init__(self,
                 tokenizer,
                 max_seq_length,
                 ignore_index=-100,
                 keep_all_keys=False,
                 inference_mode=False,
                 drop_meta=False):
        self.tokenizer = tokenizer
        self.ignore_index = ignore_index
        self.keep_all_keys = keep_all_keys
        self.max_seq_length = max_seq_length
        self.inference_mode = inference_mode
        self.drop_meta = drop_meta
        self.pad_token_id = len(tokenizer) - 1

    def _pad_tokens(self, tokens):
        pad_tokens = [self.pad_token_id] * self.max_seq_length
        pad_tokens[:len(tokens)] = tokens
        return pad_tokens

    def get_cu_seqlens(self, tokens):
        # split by eos
        cu_seqlens = (np.where(tokens == self.tokenizer.eos_token_id)[0] + 1).tolist()
        if len(cu_seqlens) == 0:
            cu_seqlens.append(len(tokens))
        else:
            if cu_seqlens[-1] != len(tokens):
                cu_seqlens.append(len(tokens))
        cu_seqlens.insert(0, 0)
        return cu_seqlens

    def get_position_ids(self, cu_seqlens):
        position_ids = []
        for i in range(1, len(cu_seqlens)):
            position_ids.extend(list(range(cu_seqlens[i] - cu_seqlens[i - 1])))
        return position_ids

    def __call__(self, meta):
        path = meta['path']
        bin_index = meta['bin_index']
        start, end = bin_index[1], bin_index[2]
        tokens = np.load(path)[start:end]
        if len(tokens) < self.max_seq_length:
            tokens = self._pad_tokens(tokens)
        cu_seqlens = self.get_cu_seqlens(tokens)
        position_ids = self.get_position_ids(cu_seqlens)
        labels = np.copy(tokens)
        input_ids = torch.LongTensor(tokens)
        labels = torch.LongTensor(labels)
        cu_seqlens = torch.LongTensor(cu_seqlens)
        position_ids = torch.LongTensor(position_ids)
        results = {'input_ids': input_ids, 'labels': labels, "cu_seqlens": cu_seqlens, "position_ids": position_ids}
        return results


@PARSER_REGISTRY.register('intern_tools')
class InternToolParser(object):
    def __init__(self,
                 tokenizer,
                 max_seq_length,
                 ignore_index=-100,
                 keep_all_keys=False,
                 inference_mode=False,
                 drop_meta=False,
                 prompt_template={},
                 use_system=True,
                 use_knowledge=True,
                 use_interpreter=True,
                 ensure_ascii=False,
                 tool_mode='merge',
                 add_bos=True):
        # system prompt won't be deleted,
        self.tokenizer = tokenizer
        self.ignore_index = ignore_index
        self.keep_all_keys = keep_all_keys
        self.max_seq_length = max_seq_length
        self.inference_mode = inference_mode
        self.drop_meta = drop_meta
        self.conversation_start = prompt_template.get("conversation_start", "<|im_start|>")
        self.conversation_end = prompt_template.get("conversation_end", "<|im_end|>")
        self.action_start = prompt_template.get("action_start", "<|action_start|>")
        self.action_end = prompt_template.get("action_end", "<|action_end|>")
        # plugin tools
        self.plugin_prompt = prompt_template.get("plugin", "<|plugin|>")
        # interpreter
        self.interpreter_prompt = prompt_template.get("interpreter", "<|interpreter|>")

        self.use_system = use_system
        self.use_knowledge = use_knowledge
        self.use_interpreter = use_interpreter
        self.ensure_ascii = ensure_ascii
        self.tool_mode = tool_mode
        self.add_bos = add_bos

    def __call__(self, meta):
        if 'input' in meta:
            messages = meta['input'].get('messages', [])
            tools = meta['input'].get('tools', [])
            interpreter = meta['input'].get('interpreter', [])
        elif "messages" in meta:
            messages = meta['messages']
            tools = meta.get('tools', [])
            interpreter = meta.get('interpreter', [])
        else:
            messages = meta
            tools = []
            interpreter = []
        tokens = []
        labels = []

        if self.tokenizer.bos_token_id is not None and self.add_bos:
            tokens.extend([self.tokenizer.bos_token_id])
            labels.extend([self.ignore_index])
        conversation_messages = messages
        if self.use_system:
            if messages[0]['role'] == 'system' and messages[0]['content'] != '':
                system = f"{self.conversation_start}system\n{messages[0]['content']}{self.conversation_end}\n"
                tokenized_system = self.tokenizer(system, return_attention_mask=False,
                                                  add_special_tokens=False)['input_ids']
                tokens.extend(tokenized_system)
                labels.extend([self.ignore_index] * len(tokenized_system))
                # remove the system item
                conversation_messages = messages[1:]

        if self.use_interpreter and (len(interpreter) > 0):
            assert (len(interpreter) == 1) and (
                        interpreter[0]["name"] == "python_interpreter"), "Only support python interpreter now!"  # noqa
            interpreter_str = f"{self.conversation_start}system name={self.interpreter_prompt}\n{interpreter[0]['description']}\n{self.conversation_end}\n"
            tokenized_interpreter = self.tokenizer(interpreter_str, return_attention_mask=False, add_special_tokens=False)['input_ids']
            tokens.extend(tokenized_interpreter)
            labels.extend([self.ignore_index] * len(tokenized_interpreter))
        if len(tools) > 0:
            plugin_tools = []
            for tool in tools:
                # use_interpreter=True and tool['function']['name']="python_interpreter" skip
                if not (self.use_interpreter and (tool['function']['name'] == "python_interpreter")):
                    plugin_tools.append(copy.deepcopy(tool['function']))
            if len(plugin_tools) > 0:
                if self.tool_mode == 'merge':
                    plugin_tools_str = json.dumps(plugin_tools, ensure_ascii=self.ensure_ascii)
                else:
                    plugin_tools_str = ''
                    for p_idx, tool in enumerate(plugin_tools):
                        plugin_tools_str += json.dumps(tool, ensure_ascii=self.ensure_ascii)
                        if p_idx != len(plugin_tools) - 1:
                            plugin_tools_str += '\n'
                plugin_tools_str = f"{self.conversation_start}system name={self.plugin_prompt}\n{plugin_tools_str}\n{self.conversation_end}\n"
                tokenized_plugin_tools = self.tokenizer(plugin_tools_str, return_attention_mask=False, add_special_tokens=False)['input_ids']
                tokens.extend(tokenized_plugin_tools)
                labels.extend([self.ignore_index] * len(tokenized_plugin_tools))

        essential_prompt_len = len(tokens)
        last_dialog_index = len(tokens)
        dialog_len_list = []
        for item in conversation_messages:
            # assert item['role'] != 'system', "only allow system at the start of conversation"
            if self.use_knowledge:
                # do not support knowledge yet
                raise NotImplementedError
            if item['role'] == 'user':
                user_info = f"{self.conversation_start}user\n{item['content']}{self.conversation_end}\n"
                tokenized_user = self.tokenizer(user_info, return_attention_mask=False,
                                                add_special_tokens=False)['input_ids']
                tokens.extend(tokenized_user)
                labels.extend([self.ignore_index] * len(tokenized_user))

            if item['role'] == 'assistant':
                assis_start = f"{self.conversation_start}assistant\n"
                tokens_assistant_start = self.tokenizer(assis_start, return_attention_mask=False,
                                                        add_special_tokens=False)['input_ids']
                tokens.extend(tokens_assistant_start)
                labels.extend([self.ignore_index] * len(tokens_assistant_start))
                assis_info = ""
                if item['content']:
                    if isinstance(item['content'], dict):
                        assis_info = json.dumps(item['content'], ensure_ascii=False)
                    else:
                        assis_info = item['content']

                if 'tool_calls' in item and len(item['tool_calls']) > 0:
                    assis_info += self.action_start
                    for tool_call in item['tool_calls']:
                        if self.use_interpreter and 'name' in tool_call['function'] and tool_call['function']['name'] == "python_interpreter":
                            assis_info += f"{self.interpreter_prompt}\n{tool_call['function']['arguments']['code']}\n"      # noqa
                        else:
                            assis_info += f"{self.plugin_prompt}\n{json.dumps(tool_call['function'], ensure_ascii=self.ensure_ascii)}\n"
                    assis_info += self.action_end
                if not self.inference_mode:
                    assis_info += f"{self.conversation_end}\n"
                tokenized_assistant = self.tokenizer(assis_info, return_attention_mask=False,
                                                     add_special_tokens=False)['input_ids']
                tokens.extend(tokenized_assistant)
                labels.extend(copy.deepcopy(tokenized_assistant))

            if item['role'] == 'tool':
                if self.use_interpreter and 'name' in item and item['name'] == "python_interpreter":
                    response_info = f"{self.conversation_start}environment name={self.interpreter_prompt}\n{item['content']}{self.conversation_end}\n"
                else:
                    response_info = f"{self.conversation_start}environment name={self.plugin_prompt}\n{item['content']}{self.conversation_end}\n"
                tokenized_response = self.tokenizer(response_info, return_attention_mask=False, add_special_tokens=False)['input_ids']
                tokens.extend(tokenized_response)
                labels.extend([self.ignore_index] * len(tokenized_response))

            if item["role"] == "assistant" and ("tool_calls" not in item):
                dialog_len_list.append(len(tokens) - last_dialog_index)
                last_dialog_index = len(tokens)

        if self.inference_mode:
            infer_tokens_assistant_prompt = self.tokenizer(f"{self.conversation_start}assistant\n", return_attention_mask=False, add_special_tokens=False)['input_ids']  # noqa
            tokens.extend(infer_tokens_assistant_prompt)
            labels.extend([self.ignore_index] * len(infer_tokens_assistant_prompt))
            return tokens, []
        if self.keep_all_keys:
            labels = copy.deepcopy(tokens)
        else:
            if self.drop_meta and len(tokens) > self.max_seq_length:
                return None
            # drop question to avoid no loss
            seq_length = 0
            for dialog_len in dialog_len_list[::-1]:
                if (seq_length + dialog_len + essential_prompt_len) >= self.max_seq_length:
                    break
                seq_length += dialog_len

            if seq_length == 0:
                tokens = tokens[:essential_prompt_len]
                labels = tokens[:essential_prompt_len]
                return None
            else:
                tokens = tokens[:essential_prompt_len] + tokens[-seq_length:]
                labels = labels[:essential_prompt_len] + labels[-seq_length:]
        input_ids = torch.LongTensor(tokens)
        labels = torch.LongTensor(labels)
        results = {'input_ids': input_ids, 'labels': labels}
        return results


@PARSER_REGISTRY.register('preprocess')
class PreProcessParser(object):
    def __init__(self,
                 tokenizer,
                 max_seq_length,
                 ignore_index=-100,
                 keep_all_keys=False,
                 inference_mode=False,
                 drop_meta=False):
        self.tokenizer = tokenizer
        self.ignore_index = ignore_index
        self.keep_all_keys = keep_all_keys
        self.max_seq_length = max_seq_length
        self.inference_mode = inference_mode
        self.drop_meta = drop_meta

    def __call__(self, meta):
        question = meta['inputs']
        answer = meta.get('outputs', "")
        tokenized_question = self.tokenizer(question, return_attention_mask=False)['input_ids']
        tokenized_answer = self.tokenizer(answer, return_attention_mask=False, add_special_tokens=False)['input_ids']
        if self.keep_all_keys:
            labels = tokenized_question + tokenized_answer
        else:
            labels = [self.ignore_index] * len(tokenized_question) + tokenized_answer
        if self.inference_mode:
            return tokenized_question + tokenized_answer, []
        else:
            tokenized_text = tokenized_question + tokenized_answer + [self.tokenizer.eos_token_id]
            labels = labels + [self.tokenizer.eos_token_id]
            if self.drop_meta and len(tokenized_text) > self.max_seq_length:
                return None
            # drop question to avoid no loss
            tokenized_text = tokenized_text[-self.max_seq_length:]
            labels = labels[-self.max_seq_length:]
            input_ids = torch.LongTensor(tokenized_text)
            labels = torch.LongTensor(labels)
            results = {'input_ids': input_ids, 'labels': labels}
        return results


@PARSER_REGISTRY.register('base')
class BaseParser(object):
    def __init__(self,
                 tokenizer,
                 max_seq_length,
                 split_paragraphs=False,
                 ignore_index=-100,
                 keep_all_keys=False,
                 inference_mode=False,
                 prompt_type="empty",
                 content_key='text',
                 drop_meta=False):
        self.tokenizer = tokenizer
        self.ignore_index = ignore_index
        self.keep_all_keys = keep_all_keys
        self.max_seq_length = max_seq_length
        self.inference_mode = inference_mode
        assert prompt_type in ["empty", "llama", "qwen", "intern", "baichuan2"], f"{prompt_type} has not supported."
        self.prompt_type = prompt_type
        self.drop_meta = drop_meta
        self.content_key = content_key
        self.split_paragraphs = split_paragraphs

    def build_input(self, raw_input_text):
        if self.prompt_type == "empty":
            prompt = raw_input_text
        elif self.prompt_type == "llama":
            prompt = f"Below is an instruction that describes a task. Write a response that appropriately completes the request.\n\n### Instruction:\n\n{raw_input_text}\n\n### Response:\n\n"  # noqa
        elif self.prompt_type == "qwen":
            # pre_system = "<|im_start|>system\nYou are a helpful assistant.<|im_end|>"
            # prompt = f"\n<|im_start|>user\n{raw_input_text}<|im_end|>\n<|im_start|>assistant\n"
            prompt = f"user\n{raw_input_text}<|im_end|>\n<|im_start|>assistant\n"
        elif self.prompt_type == "intern":
            prompt = f"<|User|>:{raw_input_text}<eoh>\n<|Bot|>:"
        elif self.prompt_type == "baichuan2":
            prompt = f"{self.tokenizer.decode(195)}{raw_input_text}{self.tokenizer.decode(196)}"
        return prompt

    def __call__(self, meta):
        if self.content_key not in meta:
            raise ValueError(f"content_key {self.content_key} not in meta keys ({meta.keys()})")
        text = self.build_input(meta[self.content_key])
        if self.split_paragraphs:
            # split text into paragraphs and tokenize each paragraph separately
            # NOTE: The decoded text will have an additional whitespace at the beginning of each paragraph
            split_text = text.split('\n\n')
            tokenized_text = []
            for i in range(len(split_text)):
                add_special_tokens = (i == 0)  # only add special tokens for the first paragraph
                tokenized_text_tmp = self.tokenizer(
                    split_text[i] + '\n\n',
                    return_attention_mask=False,
                    add_special_tokens=add_special_tokens)['input_ids']
                tokenized_text += tokenized_text_tmp
        else:
            tokenized_text = self.tokenizer(
                text, return_attention_mask=False)['input_ids']
        if self.inference_mode:
            return tokenized_text, tokenized_text
        else:
            tokenized_text += [self.tokenizer.eos_token_id]
            if self.drop_meta and len(tokenized_text) > self.max_seq_length:
                return None
            # drop question to avoid no loss
            input_ids = torch.LongTensor(tokenized_text)[-self.max_seq_length:]
            labels = input_ids.clone()
            results = {'input_ids': input_ids, 'labels': labels}
        return results


def build_augmentation(cfg):
    if 'template' in cfg['kwargs']:
        cfg['kwargs'].pop('template')
    return PARSER_REGISTRY.build(cfg)


def build_transformer(cfgs):
    transform_list = [build_augmentation(cfg) for cfg in cfgs]
    return NLPCompose(transform_list)
