import sqlite3
from dataclasses import dataclass

@dataclass
class Value:
    weight: float
    count: int
    instances: list

text = open("WeightedWords.txt").read()
data = eval(text, {"__builtins__": {}}, {"Value": Value})  # trusted files only

con = sqlite3.connect("data2.db")
con.executescript("""
DROP TABLE IF EXISTS words; DROP TABLE IF EXISTS instances;
CREATE TABLE words(word TEXT PRIMARY KEY, weight REAL, count INTEGER);
CREATE TABLE instances(word TEXT, a INTEGER, b INTEGER);
""")
con.executemany("INSERT INTO words VALUES (?,?,?)",
                [(w, v.weight, v.count) for w, v in data.items()])
con.executemany("INSERT INTO instances VALUES (?,?,?)",
                [(w, a, b) for w, v in data.items() for a, b in v.instances])
con.commit(); con.close()

# This script was created with AI to convert the .txt file to a .db file to open and read easily in DB Browser