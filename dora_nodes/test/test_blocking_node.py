"""
This is a test to see how the node handles blocking events.
"""
import dora
import time


node = dora.Node()


for event in node:
    if event["id"] == "tick1":
        print("tick1, ", time.time())
        time.sleep(10)
        print("tick1 done")
    if event["id"] == "tick2":
        print("tick2, ", time.time())
        time.sleep(5)
        print("tick2 done")
    if event["id"] == "tick3":
        print("tick3, ", time.time())
