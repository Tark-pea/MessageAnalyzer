import json

import numpy as np
import string


# ShortTexts
# text_data = np.loadtxt(
#         "NonGCMessages.csv",
#         delimiter=",",
#         quotechar='"',
#         comments=None,
#         dtype=str,
#         encoding="utf-8",  # needed for characters like ’ and ￼
#         skiprows=1,
#     )
# catagories = np.unique(messages_data[:,0])
# print(messages_data[0])


# print(np.mean(seconds))
# tokenize, seperate by spaces and remove punctuation

class Value:
    def __init__(self, weight: float = 1.0, count: int = 0, instances=None):
        self.weight = weight
        self.count = count
        self.instances = instances if instances is not None else np.array([])  # [(id, index), ...]
        # Things should be formatted like 'is': Value(weight=0.1, count=10, instances=[(1, 0), (5, 7)]

    def to_dict(self):
        return {"weight": self.weight, "count": self.count, "instances": self.instances}

    @classmethod
    def from_dict(cls, d):
        return cls(
            d["weight"],
            d["count"],
            [np.array(i) for i in d["instances"]],  # JSON turns tuples into lists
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
        self.instances = np.vstack([self.instances, np.array([msg_id, index])])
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
                dictionary[x] = Value(instances=np.array([np.array([int(ids), indexies[x]])]))
            else:
                dictionary[x].weight *= 0.9  # Need to switch to tf-idf
                dictionary[x].append(int(ids), indexies[x])  # message id and index in text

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


# texts = text_data[:,0]+ text_data[:,2]
# print(tokenize(text_data)) # in format: message_id, handle_id, text, is_from_me, sent_at, read_at, seconds_to_read
# save_words(tokenize(text_data))


# Relative index function
def relIndex(listArr):
    # word | percent distance (magnitude) within message
    dictArr = {}
    index = 0
    length = len(listArr)
    for word in listArr:
        dictArr[word] = index / (length)
        index += 1

    return dictArr


def find_word_instances(word, index, words_dict, full_database):
    if word not in words_dict:
        return [], False
    instances = words_dict[word].instances
    # print(type(instances)) # <class 'numpy.ndarray'>
    result = []
    if instances.size == 0:
        return [], False

    try:
        #
        print(index)
        print(instances[:,1])
        if index not in instances[:, 1]:  # this dont work
            for msg_id, index in instances:
                try:
                    row = full_database[full_database[:, 0].astype(int) == msg_id][0]
                    text = row[2]
                    result.append((msg_id, index, text))
                except IndexError:
                    print("balls")  # FIX
            return result, True
        else:
            result = instances[instances[:, 1] == index][0]  # neither does this
            print(result)
            return result, False
    except IndexError:
        print("balls")  # FIX
        pass


def find_closest_messages(message, data, dictionary):
    options = {}
    rel_index = relIndex(message)
    index = 0
    for word in message:
        options[word] = find_word_instances(word, rel_index[word], dictionary, data)
        index += 1
    return options

    # {'how': (array([52., 0.125]), False), 'are': (
    #     [(np.float64(2.0), np.float64(0.125), np.str_('and are you coming to dinner with us')),
    #      (np.float64(52.0), np.float64(0.25), np.str_('Wait, how are we doing the top part?')),
    #      (np.float64(78.0), np.float64(0.2727272727272727),
    #       np.str_('ok well we are heading down so fi behind res hall'))], True),
    #  'you': (array([5., 0.11111111]), False)}


def get_general_weight(options, prompt):
    list_of_options = np.array([options.values()])
    message_weights = np.array([])
    for message in list_of_options:
        weight = 0
        for word in tokenize(message[2]):
            if word in prompt:
                weight += word[1]
        message_weights = np.append(message_weights, [message[0], weight])
    return message_weights


def get_length_weight(options, prompt):
    list_of_options=np.array([options.values()])
    message_weights = np.array([])
    for message in list_of_options:
        weight = len(prompt)/len(tokenize(message[2]))
        message_weights = np.append(message_weights, [message[0], weight])
    return message_weights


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

    notMyTexts = data[data[:, 3].astype(int) == 0]

    # weightedWords = load_words()
    weightedWords = make_words(notMyTexts)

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
        messages = find_closest_messages(tokenized_input, notMyTexts, weightedWords)
        print("Closest messages:", messages)


main()
