import os
import torch
import torch.nn.functional as F

# change it with respect to the original model
from config import LlamaConfig
from llama import load_pretrained
from tokenizer import Tokenizer

class LlamaZeroShotClassifier(torch.nn.Module):
	def __init__(self, config: LlamaConfig, tokenizer: Tokenizer, label_names: list[str]):
		super(LlamaZeroShotClassifier, self).__init__()
		self.num_labels = config.num_labels
		self.llama = load_pretrained(config.pretrained_model_path)
		# Zero-shot classification does not require updating llama paramters.
		for param in self.llama.parameters():
			param.requires_grad = False
		assert len(label_names) == self.num_labels
		self.tokenizer = tokenizer
		self.label_name_ids = [tokenizer.encode(label, bos=False, eos=False) for label in label_names]


	def forward(self, input_ids):
		# compute the completion probability of each label string
		logits, _ = self.llama(input_ids)
		log_probabilities = F.log_softmax(logits, dim=-1)
		label_probabilities = torch.zeros((log_probabilities.shape[0], self.num_labels), device=log_probabilities.device)
		for i, label_token_ids in enumerate(self.label_name_ids):
			total_log_prob = torch.sum(log_probabilities[:, :, label_token_ids], axis=-1)
			label_probabilities[:, i] = total_log_prob[:, 0]
		return label_probabilities

class LlamaEmbeddingClassifier(torch.nn.Module):
	def __init__(self, config):
		super(LlamaEmbeddingClassifier, self).__init__()
		self.num_labels = config.num_labels
		self.llama = load_pretrained(config.pretrained_model_path)
		# If we use pretrain mode, we freeze Llama parameters.
		for param in self.llama.parameters():
			if config.option == 'pretrain':
				param.requires_grad = False
			elif config.option == 'finetune':
				param.requires_grad = True

		self.dropout = torch.nn.Dropout(config.hidden_dropout_prob)
		self.advanced = getattr(config, 'advanced', os.environ.get('MINLLAMA_ADVANCED', '0') == '1')
		config.advanced = self.advanced
		dim = self.llama.config.dim
		if self.advanced:
			self.pad_id = Tokenizer().pad_id
			self.classifier_head = torch.nn.Sequential(
				torch.nn.Linear(3 * dim, dim),
				torch.nn.GELU(),
				torch.nn.Dropout(config.hidden_dropout_prob),
				torch.nn.Linear(dim, self.num_labels),
			)
		else:
			self.classifier_head = torch.nn.Linear(dim, self.num_labels)

	def forward(self, input_ids):
		'''
		1) Find the hidden state after the final token of the input sequence
		2) Apply dropout (self.dropout) to the hidden state at training time to mitigate
		   overfitting.
		2) Pass this through the classifier head (self.classifier_head), which will return
		   logits (unnormalized probabilities) over all classes.
		3) Take the log-softmax of the logits and return log-probabilities over all classes.
		'''
		# todo
		if self.advanced:
			mask = input_ids.ne(self.pad_id)
			_, hidden_states = self.llama(input_ids, attention_mask=mask)
			positions = torch.arange(input_ids.size(1), device=input_ids.device)
			last_positions = positions.expand_as(input_ids).masked_fill(~mask, -1).amax(dim=1)
			batch = torch.arange(input_ids.size(0), device=input_ids.device)
			last_hidden = hidden_states[batch, last_positions.clamp_min(0)]
			weights = mask.unsqueeze(-1).to(hidden_states.dtype)
			mean_hidden = (hidden_states * weights).sum(dim=1) / weights.sum(dim=1).clamp_min(1)
			max_hidden = hidden_states.masked_fill(~mask.unsqueeze(-1), float('-inf')).amax(dim=1)
			pooled_output = torch.cat((last_hidden, mean_hidden, max_hidden), dim=-1)
		else:
			_, hidden_states = self.llama(input_ids)
			pooled_output = hidden_states[:, -1, :]
		logits = self.classifier_head(self.dropout(pooled_output))
		return F.log_softmax(logits, dim=-1)
