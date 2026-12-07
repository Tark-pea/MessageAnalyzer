import json
import math

import numpy as np
import string

import datetime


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


class Value:
    def __init__(self, weight: float = 1.0, count: int = 0, instances=None):
        self.weight = weight
        self.count = count
        self.instances = instances if instances is not None else np.array([])  # [(id, index), ...]
        # Things should be formatted like 'is': Value(weight=0.1, count=10, instances=[(1, 0), (5, 7)]

    def to_dict(self):
        return {
            "weight": float(self.weight),
            "count": int(self.count),
            "instances": self.instances.tolist(),
        }

    @classmethod
    def from_dict(cls, d):
        return cls(
            d["weight"],
            d["count"],
            d["instances"],  # JSON turns tuples into lists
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
        ids = int(row[0])
        text = tokenize(row[2])
        indexies = relIndex(text)
        for x in text:
            if x not in dictionary:
                dictionary[x] = Value(instances=np.array([[ids, indexies[x]]]))
            else:
                #dictionary[x].weight *= 0.9  # Need to switch to tf-idf
                dictionary[x].append(ids, indexies[x])  # message id and index in text

    N = len(data)
    for v in dictionary.values():
        v.instances = np.array(v.instances, dtype=float).reshape(-1, 2)
        df = len(np.unique(v.instances[:, 0]))  # messages containing the word
        v.weight = math.log((1 + N) / (1 + df)) + 1 # tf-idf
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


def find_word_instances(word, index, words_dict, id_to_text):
    if word not in words_dict:
        return [], False
    inst = np.asarray(words_dict[word].instances, dtype=float).reshape(-1, 2)
    if inst.size == 0:
        return [], False

    close = np.isclose(inst[:, 1], index, atol=0.1)
    if close.any():
        hits, matched = inst[close], True
    else:
        hits, matched = inst, False

    result = [
        [int(i), float(p), id_to_text[int(i)]]
        for i, p in hits
        if int(i) in id_to_text
    ]
    return result, matched


def find_closest_messages(message, id_to_text, dictionary):
    options = {}
    rel_index = relIndex(message)
    index = 0
    for word in message:
        options[word] = find_word_instances(word, rel_index[word], dictionary, id_to_text)[0]
        index += 1
    return options

    # {'how': ([(10, 0.0, np.str_('how did you answer the last question of this "what observations can you make"'))], True),
    # 'are': ([(78, 0.2727272727272727, np.str_('ok well we are heading down so fi behind res hall'))], True),
    # 'you': ([(90, 0.6428571428571429, np.str_('ill try and send you the sheets today if you wanna look at them')), (90, 0.6428571428571429, np.str_('ill try and send you the sheets today if you wanna look at them')), (135, 0.5714285714285714, np.str_('let me know if you get it'))], True)}


def _flat(options):
    for group in options:
        for msg in group:
            yield msg

def _ids(options):
    # unique IDs in first-seen order, shared by every scorer
    return list(dict.fromkeys(m[0] for m in _flat(options)))

def _to_array(ids, d):
    return np.array([[i, d[i]] for i in ids], dtype=float)


def get_general_weight(options, prompt, weighted_words):
    ids = _ids(options)
    d = {i: 0.0 for i in ids}
    for msg in _flat(options):
        tokens = tokenize(str(msg[2]))
        if not tokens:
            continue
        for word in set(tokens):
            if word in prompt and word in weighted_words:
                tf = tokens.count(word) / len(tokens)
                d[msg[0]] += tf * weighted_words[word].weight
    return _to_array(ids, d)


def get_length_weight(options, prompt, scaler=1):
    ids = _ids(options)
    d = {}
    for msg in _flat(options):
        if msg[0] in d:
            continue
        n = len(tokenize(str(msg[2])))
        ratio = len(prompt) / n if n else 0
        d[msg[0]] = 1 / (1 - ratio) if ratio != 1 else 10
    return _to_array(ids, d)


def group_word_weight(input, options):
    ids = _ids(options)
    d = {i: 0 for i in ids}
    for msg in _flat(options):
        tokens = tokenize(str(msg[2]))
        prev = [0] * (len(tokens) + 1)
        best = 0
        for i in range(len(input)):
            cur = [0] * (len(tokens) + 1)
            for j in range(len(tokens)):
                if input[i] == tokens[j]:
                    cur[j + 1] = prev[j] + 1
                    best = max(best, cur[j + 1])
            prev = cur
        d[msg[0]] = max(d[msg[0]], best)
    return _to_array(ids, d)


def get_word_num_weight(options, prompt):
    ids = _ids(options)
    d = {i: 0 for i in ids}
    for msg in _flat(options):
        d[msg[0]] += sum(1 for w in tokenize(str(msg[2])) if w in prompt)
    return _to_array(ids, d)


def is_exact_matchs(options, prompt):
    ids = _ids(options)
    d = {i: 1 for i in ids}
    for msg in _flat(options):
        if tokenize(str(msg[2])) == prompt:
            d[msg[0]] = 1000
    return _to_array(ids, d)


def select_message(options, prompt, weighted_words):
    list_of_options = list(options.values())

    general_weight = get_general_weight(list_of_options, prompt, weighted_words)
    length_weight = get_length_weight(list_of_options, prompt, 0)
    num_weight = get_word_num_weight(list_of_options, prompt)
    grouped_words = group_word_weight(prompt, list_of_options)
    is_exact = is_exact_matchs(list_of_options, prompt)

    #print(general_weight.shape, length_weight.shape, num_weight.shape, grouped_words.shape, is_exact.shape )

    weights_total = np.column_stack((general_weight, length_weight[:, 1], num_weight[:, 1], grouped_words, is_exact))
    # normalize if necessary
    weights_total[:, 1] = (weights_total[:, 1] + (weights_total[:, 2] * weights_total[:, 3]) + weights_total[:, 4]) * is_exact[:, 1]
    weights_total = weights_total[:, :2]
    weights_total = weights_total[weights_total[:, 1].argsort()[::-1]]
    print(float(list(weights_total[0])[0]))
    return list(weights_total[0])


def get_output_message(data, index):
    if index >= len(data):
        print("Message id not found.")
        return None

    handle_id = int(data[index][1])

    index += 1
    while index < len(data):
        row = data[index]
        if int(row[3]) == 1 and int(row[1]) == handle_id:
            return index  # row of my reply
        index += 1

    print("Message id not found.")
    return None # returns message_id from me


def print_message(data, message_row, message_weight=1):
    if 0 <= message_row < len(data):
        orig = data[message_row]
        print(f"Message ID: {orig[0]} | Handle: {orig[1]} | Weight: {message_weight}| Text: \n{orig[2]} | ")
    else:
        print("Failed to print message.")




def main():
    data = np.loadtxt(
        "NonGCMessages.csv", # ShortTexts.csv
        delimiter=",",
        quotechar='"',
        comments=None,
        dtype=str,
        encoding="utf-8",  # needed for characters like ’ and ￼
        skiprows=1,
    ) # in format: message_id, handle_id, text, is_from_me, sent_at, read_at, seconds_to_read

    notMyTexts = data[data[:, 3].astype(int) == 0]
    id_to_text = {int(r[0]): r[2] for r in notMyTexts}

    #weightedWords = load_words()
    weightedWords = make_words(notMyTexts)
    # save_words(weightedWords)
    # print(data.dtype, data.shape, data.nbytes / 1e6, "MB")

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
        messages = find_closest_messages(tokenized_input, id_to_text, weightedWords)
        if sum(score_dict.values()) == 0:
            print("No messages found.")
            continue
        #print("Closest messages:", messages)
        selected_message_id = select_message(messages, tokenized_input, weightedWords)
        print("Selected message ID:", selected_message_id)
        index = list(data[:, 0].astype(int)).index(selected_message_id[0])
        orig_time = datetime.datetime.strptime(data[index][4], "%Y-%m-%d %H:%M:%S").timestamp()
        #print_message(data, index-1, selected_message_id[1])
        print_message(data, index, selected_message_id[1])
        response_row = get_output_message(data, index)
        if response_row is not None:
            response_time = datetime.datetime.strptime(data[response_row][4], "%Y-%m-%d %H:%M:%S").timestamp()
            print_message(data, response_row)
            print()
            if data[index][5] != "":
                read_time = datetime.datetime.strptime(data[index][5], "%Y-%m-%d %H:%M:%S").timestamp()
                print(f"Original message was read {read_time - orig_time} seconds after it was sent.")
            print(f"Response was sent {response_time - orig_time} seconds after original message.")


if __name__ == "__main__":
    main()
