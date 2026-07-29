"""
ChemBERTa_PEFT.py

Creation Date: 05/11/2026

Author: Yulin Zhao
"""

from torch.nn import Linear, Module, ModuleList, ReLU, Dropout, Sigmoid
from transformers import AutoModel
from peft import LoraConfig, get_peft_model


class ChemBERTa_PEFT(Module):
    def __init__(
        self,
        lora_r=8,
        lora_dropout=0.1,
        linear_dim=32,
        num_linear_layer=3,
        dropout_rate=0.5,
    ):
        super().__init__()

        chemBERTa = AutoModel.from_pretrained("DeepChem/ChemBERTa-100M-MLM")

        lora_config = LoraConfig(
            r=lora_r,
            lora_alpha=2 * lora_r,
            target_modules=["query", "value"],
            lora_dropout=lora_dropout,
            bias="none",
        )
        self.chemBERTa = get_peft_model(chemBERTa, lora_config)

        self.linear_list = ModuleList(
            [
                Linear(
                    768 if i == 0 else linear_dim,
                    1 if i == num_linear_layer - 1 else linear_dim,
                )
                for i in range(num_linear_layer)
            ]
        )
        self.relu = ReLU()
        self.dropout = Dropout(dropout_rate)

        self.sigmoid = Sigmoid()

        self.dropout_rate = dropout_rate

    def forward(self, input_ids, attention_mask):
        x = self.chemBERTa(input_ids, attention_mask).last_hidden_state[:, 0]

        for index, linear in enumerate(self.linear_list):
            if index != len(self.linear_list) - 1:
                x = linear(x)
                x = self.relu(x)
                x = self.dropout(x)
            else:
                x = linear(x)

        return x if self.training else self.sigmoid(x)
