import numpy as np
import torch
import torch.nn.functional as F


class Vocab:
    """
    Vocabulary that maps strings to token ids and vice versa.
    Special tokens: <BOS>, <EOS>, <UNK>
    """

    def __init__(
        self, 
        tokens,
        bos_token="_BOS_",
        eos_token="_EOS_",
        unk_token="_UNK_"
    ):
        self.tokens = tokens
        # your code here \/
        self.bos_token = bos_token
        self.eos_token = eos_token
        self.unk_token = unk_token
        self.id_to_token = {}
        self.token_to_id = {}
        for i, token in enumerate(self.tokens):
            self.id_to_token[i] = token
            self.token_to_id[token] = i
        self.eos_idx = 1
        self.bos_idx = 0
        self.unk_idx = 2
        # your code here /\
        
        assert {bos_token, eos_token, unk_token}.issubset(set(tokens)), \
            f"Missing special tokens. Expected: {bos_token}, {eos_token}, {unk_token}"

    def __len__(self):
        return len(self.tokens)

    @staticmethod
    def from_lines(lines, bos="_BOS_", eos="_EOS_", unk='_UNK_'):
        """Create vocabulary from a list of strings."""
        tokens = sorted(set('\n'.join(list(lines)).split()))
        tokens = [t for t in tokens if t not in (bos, eos, unk) and len(t)]
        tokens = [bos, eos, unk] + tokens
        return Vocab(tokens, bos, eos, unk)
    

    def tokenize(self, string):
        """Сonverts string to a list of tokens"""
        # your code here \/
        a = list(('_BOS_ '+string+" _EOS_").split())
        return ([self.token_to_id.get(token, self.token_to_id[self.unk_token]) for token in a])
        # your code here /\
        

    def to_matrix(self, lines, max_len=None, dtype=torch.int64, device="cpu"):
        """
        Сonvert variable length token sequences into a fixed size matrix.

        :param lines: list of tokenized strings (space-separated)
        :param max_len: maximum sequence length 
        :returns: tensor [batch_size, max_len]
        """
        # your code here \/
        if max_len is None:
            max_len = max(len(line.split()) for line in lines) + 2
            print(f"Warning: max_len was None. Set to {max_len} based on batch.")
        matrix = np.zeros((len(lines),max_len), dtype = np.int64) + 1
        for i,line in enumerate(lines):
            tokens = self.tokenize(line)
            cur_len = len(tokens)
            if cur_len<max_len:
                matrix[i,0:cur_len] = tokens
            else:
                matrix[i,:] = tokens[:max_len]
        # your code here /\
        return torch.tensor(matrix, dtype=dtype, device=device)

    def to_lines(self, matrix, crop=True):
        """
        Convert matrix of token ids into strings

        :param matrix: matrix of token ids, shape=[batch_size, max_len]
        :param crop: if True, crops BOS and EOS from line
        :return:        
        """
        # your code here \/
        if torch.is_tensor(matrix):
            matrix = matrix.detach().cpu().numpy()
        lines = []
        for i in range(matrix.shape[0]):
            line = matrix[i,:]
            eos_pos = np.where(line == self.token_to_id[self.eos_token])
            sep = eos_pos[0][0] if len(eos_pos[0]) > 0 else len(line)
            if crop:
                line = line[1:sep]
            else:
                line = line[:sep + (1 if len(eos_pos) > 0 else 0)]
            lines.append(" ".join([self.id_to_token[id] for id in line]))
        # your code here /\
        return lines
    
    def compute_mask(self, input_ix):
        """ compute a boolean mask that equals "1" until first EOS (including that EOS) """
        # your code here \/
        eos_mask = input_ix == self.token_to_id[self.eos_token]
        cums_mx =  torch.cumsum(eos_mask,dim = 1)
        mask = (cums_mx-eos_mask.long())==0
        return mask
        # your code here /\
