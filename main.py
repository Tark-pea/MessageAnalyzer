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
        self.instances.append(msg_id, index)
        self.count += 1


def make_words(data):
    dictionary = {}

    for row in data:
        ids = row[0].astype(int)
        text = tokenize(row[2])
        # The stripping of … and ” did not work
        indexies = relIndex(text)
        x_index = 0
        for x in text:
            if x not in dictionary:
                # print(x)
                dictionary[x] = Value()
            else:
                dictionary[x].weight *= 0.9 # Need to switch to tf-idf

            dictionary[x].append(int(ids), indexies[x]) # message id and index in text
            x_index += 1

    return dictionary

def tokenize(message):
    return str(message).lower().strip().strip("`~;”…").translate(str.maketrans('', '', string.punctuation)).split(" ")


def save_words(words: dict, path="WeightedWords.json"):
    with open(path, "w") as f:
        json.dump({k: v.to_dict() for k, v in words.items()}, f)


def load_words(path="WeightedWords.json") -> dict:
    with open(path) as f:
        raw = json.load(f)
    return {k: Value.from_dict(v) for k, v in raw.items()}


#texts = text_data[:,0]+ text_data[:,2]
#print(tokenize(text_data)) # in format: message_id, handle_id, text, is_from_me, sent_at, read_at, seconds_to_read
#save_words(tokenize(text_data))


# Relative index function
def relIndex(listArr):
    # word | percent distance (magnitude) within message
    dictArr = {}
    index = 0
    length = len(listArr)
    for word in listArr:
        dictArr[word] = index/(length)
        index +=1

    return dictArr


def find_word_instances(word, index, words_dict, full_database):
    if word not in words_dict:
        return []
    instances = words_dict[word].instances
    result = []
    print(instances[1])
    try:
        if index not in instances[1]:
            for msg_id, index in instances:
                try:
                    row = full_database[full_database[:, 0].astype(int) == msg_id][0]
                    text = row[2]
                    result.append((msg_id, index, text))
                except IndexError:
                    print("balls")
            return result, True
        else:
            result=instances[1]
            return result, False
    except IndexError:
        #print(instances)
        pass

def relIndexWord(input, message):
    score = 0
    index = 0
    for x in input:
        if x in message:
            score += 1
            if input[index + 1] in message:
                score += 1
                index2 = message.index(input[index + 1])
                for x in input[index + 2:]:
                    if x in message[index2 + 1:]:
                        score += 1
                        index2 += 1
                    else:
                        break
            else:
                break
        index += 1
    return score


def find_closest_messages(message, data, dictionary):
    options={}
    rel_index = relIndex(message)
    index = 0
    for word in message:
        options[word] = find_word_instances(word, rel_index[word], dictionary, data)
        index += 1
    return options


def main():
    data = np.loadtxt(
        "ShortTexts.csv",
        delimiter=",",
        quotechar='"',
        comments=None,
        dtype=str,
        encoding="utf-8",  # needed for characters like ’ and ￼
        skiprows=1,
    )

    #weightedWords = load_words()
    weightedWords = make_words(data)


    while True:
        user_input = input("Enter a message: ")
        tokenized_input = tokenize(user_input)
        score_dict = {}
        for word in tokenized_input:
            if word in weightedWords:
                score_dict[word] = weightedWords[word].weight
            else:
                score_dict[word] = 0
        print("Word scores:", score_dict)
        messages = find_closest_messages(tokenized_input, data, weightedWords)
        print("Closest messages:", messages)

main()