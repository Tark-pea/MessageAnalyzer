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

    for v in dictionary.values():
        v.instances = np.array(v.instances, dtype=float).reshape(-1, 2)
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


def get_general_weight(options, prompt, weighted_words):
    message_weights = [[0,0]]
    for message in options:
        for msg in message:
            weight = 0
            for word in tokenize(str(msg[2])):
                if word in prompt:
                    weight += weighted_words[word].weight # deal wti it

            if msg[0] not in [row[0] for row in message_weights]:
                arr = [msg[0], weight]
                message_weights.append(arr)
            else:
                y = np.array(message_weights)
                x = np.where(y == msg[0])[0][0]
                message_weights[x][1] += weight # band-aid fix, really jank

    return np.asarray(message_weights)[1:]


def get_length_weight(options, prompt):
    message_weights = [[0,0]]
    for group in options:
        for message in group:
            weight = len(prompt)/len(tokenize(message[2]))
            message_weights.append([message[0], weight])

    return np.asarray(message_weights)[1:]


def select_message(options, prompt, weighted_words):
    list_of_options= list(options.values())


    general_weight = get_general_weight(list_of_options, prompt, weighted_words)
    print(general_weight)
    length_weight = get_length_weight(list_of_options, prompt)
    print(length_weight)
    weights_total = np.column_stack((general_weight, length_weight[1]))
    #normalize if necissary

    weights_total[:, 1] = weights_total[:, 1] + weights_total[:, 2]


def get_output_message(data, message_id):
    try:
        orig = data[data[:,0].astype(int) == message_id][0]
    except IndexError:
        print("Message id not found.")
        return None

    handle_id = int(orig[1])
    correct_handle = data[data[:,1].astype(int) == handle_id]

    found = False
    myID = message_id
    while not found:
        try:
            my_message = correct_handle[correct_handle[:, 0].astype(int) == myID][0]
        except IndexError:
            print("Message id not found.")
            pass
        if my_message[3].astype(int) == 1:
            break
        else:
            myID +=1

    return myID # returns message_id from me


def print_message(data, message_id):
    try:
        orig = data[data[:,0].astype(int) == message_id][0]
        print(f"Message ID: {orig[0]} | Handle: {orig[1]} | Text: \n{orig[2]} ")
    except IndexError:
        print("Message id not found.")


def main():
    data = np.loadtxt(
        "ShortTexts.csv", # ShortTexts.csv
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
    #save_words(weightedWords)
    #print(data.dtype, data.shape, data.nbytes / 1e6, "MB")

    output = get_output_message(data, 50)  # should return 51
    print_message(data,output)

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
        print("Closest messages:", messages)
        selected_message = select_message(messages, tokenized_input, weightedWords)

        #get_output_message(data, 50) # should return 51


if __name__ == "__main__":
    main()
