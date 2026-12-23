import xml.etree.ElementTree as ET
from pathlib import Path

xml_path = next(
    Path("dataset/raw/pan12/test").rglob(
        "pan12-sexual-predator-identification-test-corpus-2012-05-17.xml"
    )
)

annotated = {
    "001642060867dc1119343316fc21926c": {12, 19, 25, 26, 28, 32, 42, 47, 49, 59, 63, 77, 81},
    "0034f28e003890bc5ae2cc52eb5d0759": {60, 78, 86},
    "003ec8f1205bd22223642cbc421c24d2": {11, 13, 15, 16},
    "008862aa127e7d996e75cda14101d261": {47, 109, 113},
    "00dba409452db6ea8d7b1bd41e439430": {72},
}

def local_tag(element):
    return element.tag.split("}")[-1]

print("\nANNOTATED POSITIVE MESSAGES")
print("=" * 70)

for event, conversation in ET.iterparse(xml_path, events=("end",)):

    if local_tag(conversation) != "conversation":
        continue

    conversation_id = conversation.attrib.get("id", "")

    if conversation_id in annotated:

        for message in conversation.iter():

            if local_tag(message) != "message":
                continue

            line_id = message.attrib.get("line") or message.attrib.get("id")

            try:
                line_number = int(line_id)
            except (ValueError, TypeError):
                continue

            if line_number in annotated[conversation_id]:

                text = " ".join("".join(message.itertext()).split())

                print(f"\nConversation: {conversation_id}")
                print(f"Line: {line_number}")
                print(f"Message: {text}")

        del annotated[conversation_id]

    conversation.clear()

    if not annotated:
        break

print("\nExtraction completed.")