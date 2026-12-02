import json

import numpy as np
import string

#ShortTexts
# text_data = np.loadtxt(
#         "NonGCMessages.csv",
#         delimiter=",",
#         quotechar='"',
#         comments=None,
#         dtype=str,
#         encoding="utf-8",  # needed for characters like ’ and ￼
#         skiprows=1,
#     )
#catagories = np.unique(messages_data[:,0])
#print(messages_data[0])


#print(np.mean(seconds))
# tokenize, seperate by spaces and remove punctuation

class Value:
    def __init__(self, weight: float = 1.0, count: int = 0, instances=None):
        self.weight = weight
        self.count = count
        self.instances = instances if instances is not None else []  # [(id, index), ...]
        # Things should be formatted like 'is': Value(weight=0.1, count=10, instances=[(1, 0), (5, 7)]

    def to_dict(self):
        return {"weight": self.weight, "count": self.count, "instances": self.instances}

    @classmethod
    def from_dict(cls, d):
        return cls(
            d["weight"],
            d["count"],
            [tuple(i) for i in d["instances"]],  # JSON turns tuples into lists
        )

    def __repr__(self):
        return (f"Value(weight={self.weight}, count={self.count}, "f"instances={self.instances})")

    def __add__(self, other):
        return Value(
            self.weight + other.weight,
            self.count + other.count,
            self.instances + other.instances,
        )

    def append(self, msg_id, index):
        self.instances.append((msg_id, index))
        self.count += 1


def tokenize(data):
    dictionary = {}

    for row in data:
        ids = row[0].astype(int)
        text = str(row[2]).lower().strip().strip("”….").translate(str.maketrans('', '', string.punctuation)).split(" ")
        # The stripping of … and ” did not work

        x_index = 0
        for x in text:
            if x not in dictionary:
                # print(x)
                dictionary[x] = Value()
            else:
                dictionary[x].weight *= 0.9 # Need to switch to tf-idf

            dictionary[x].append(int(ids), x_index) # message id and index in text
            x_index += 1

    return dictionary

#texts = text_data[:,0]+ text_data[:,2]
#print(tokenize(text_data)) # in format: message_id, handle_id, text, is_from_me, sent_at, read_at, seconds_to_read

def save_words(words: dict, path="WeightedWords.json"):
    with open(path, "w") as f:
        json.dump({k: v.to_dict() for k, v in words.items()}, f)


def load_words(path="WeightedWords.json") -> dict:
    with open(path) as f:
        raw = json.load(f)
    return {k: Value.from_dict(v) for k, v in raw.items()}


#save_words(tokenize(text_data))

weightedWords = load_words()

userInput = input("Enter a prompt: ")
userInput = str(userInput).lower().strip().strip("”….").translate(str.maketrans('', '', string.punctuation))
for word in userInput.split(" "):
    print(weightedWords[word])
    #if word in weightedWords:


# Relative index function
def relIndex(listArr):
    # word | percent distance (magnitude) within message
    dictArr = {}
    index = 0
    text = listArr.split(" ")
    length = len(text)
    for word in text:
        dictArr[word] = index/(length-1)
        index +=1

    return dictArr

print(relIndex(userInput))

def find_word_instances(word, index, words_dict, full_database):
    if word not in words_dict:
        return []
    instances = words_dict[word].instances
    result = []
    if index not in instances[1]:
        for msg_id, index in instances:
            row = full_database[full_database[:, 0].astype(int) == msg_id][0]
            text = row[2]
            result.append((msg_id, index, text))
        return result, True
    else:
        result=instances[1]
        return result, False