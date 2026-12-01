import numpy as np

text_data = np.loadtxt(
        "ShortTexts.csv",
        delimiter=",",
        quotechar='"',
        comments=None,
        dtype=str,
        encoding="utf-8",  # needed for characters like ’ and ￼
        skiprows=1,
    )
#catagories = np.unique(messages_data[:,0])
#print(messages_data[0])


#print(np.mean(seconds))
# tokenize, seperate by spaces and remove punctuation

class Value:
    def __init__(self, weight: float = 1.0, count: int = 0, instances=None):
        self.weight = weight
        self.count = count
        self.instances = instances if instances is not None else []  # [(id, index), ...]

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
        text = str(row[2]).lower().strip().split(" ")

        x_index = 0
        for x in text:
            if x not in dictionary:
                # print(x)
                dictionary[x] = Value()
            else:
                dictionary[x].weight *= 0.9

            dictionary[x].append(int(ids), x_index) # message id and index in text
            x_index += 1

    return dictionary

#texts = text_data[:,0]+ text_data[:,2]
print(tokenize(text_data)) # in format: message_id, handle_id, text, is_from_me, sent_at, read_at, seconds_to_read