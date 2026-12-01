import numpy as np
import pandas as pd

#df = pd.read_csv("NonGCMessages.csv")

data = np.loadtxt(
    "NonGCMessages.csv",
    delimiter=",",
    quotechar='"',
    comments=None,
    dtype=str,
    encoding="utf-8",   # needed for characters like ’ and ￼
)
#catagories = np.unique(messages_data[:,0])
#print(messages_data[0])

#ids       = data[:, 0].astype(int)
#sender    = data[:, 1].astype(int)
#text      = data[:, 2]
#flag      = data[:, 3].astype(int)
#sent      = data[:, 4].astype("datetime64[s]")
#read      = data[:, 5].astype("datetime64[s]")
#seconds   = data[:, 6].astype(int)


#print(np.mean(seconds))
# tokenize, seperate by spaces and remove punctuation
def tokenise():
    text_data = np.loadtxt(
        "Texts.csv",
        delimiter=",",
        quotechar='"',
        comments=None,
        dtype=str,
        encoding="utf-8",  # needed for characters like ’ and ￼
    )


class Value:
    def __init__(self, weight:float, count:int, instances:np.array):
        self.weight = weight
        self.count = count
        self.instances = instances

    def __add__(self, other):
        out = Value(self.data + other.data, (self, other), '+')
        return out