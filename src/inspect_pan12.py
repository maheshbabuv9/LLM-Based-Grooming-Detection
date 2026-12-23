import xml.etree.ElementTree as ET
from pathlib import Path

# Locate the training XML file
xml_files = list(
    Path("dataset/raw/pan12/training").rglob("*.xml")
)

if not xml_files:
    raise FileNotFoundError("Training XML file not found!")

xml_path = xml_files[0]

print("Reading XML:", xml_path)

# Read the XML one conversation at a time
count = 0

for event, conversation in ET.iterparse(xml_path, events=("end",)):

    if conversation.tag == "conversation":

        print("\nConversation ID:", conversation.get("id"))

        for message in conversation.findall("message")[:3]:

            author = message.findtext("author", default="")
            line = message.get("line")
            text = message.findtext("text", default="")

            print("Line:", line)
            print("Author:", author)
            print("Message:", text[:200])
            print("-" * 40)

        count += 1
        conversation.clear()

        if count == 1:
            break

print("\nXML inspection completed!")