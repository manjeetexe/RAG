from pinecone import Pinecone
import os
from dotenv import load_dotenv

load_dotenv()

api_key = os.getenv("PINECONE_API_KEY")
host = os.getenv("PINECONE_HOST")

if not api_key or not host:
    raise ValueError("PINECONE_API_KEY or PINECONE_HOST not found in environment variables")

pc = Pinecone(api_key=api_key)
index = pc.Index(host=host)

records = [
    {
        "_id": "tf1",
        "text": "Techfest IIT Bombay is Asia's largest science and technology festival, held annually at the Indian Institute of Technology Bombay.",
    },
    {
        "_id": "tf2",
        "text": "The event features a variety of competitions including robotics, coding, and business plan contests, attracting participants from all over India.",
    },
    {
        "_id": "tf3",
        "text": "Techfest hosts keynote speeches and workshops led by renowned scientists, entrepreneurs, and industry leaders.",
    },
    {
        "_id": "tf4",
        "text": "Apart from competitions, Techfest also organizes cultural performances, exhibitions, and panel discussions on emerging technologies.",
    },
    {
        "_id": "tf5",
        "text": "The festival usually takes place in December and spans over 3 to 4 days, welcoming thousands of visitors each year.",
    },
    {
        "_id": "tf6",
        "text": "Techfest has an extensive outreach program, collaborating with schools and colleges across India to promote science education.",
    },
    {
        "_id": "tf7",
        "text": "The festival also runs social initiatives focusing on sustainability, innovation, and community welfare.",
    },
    {
        "_id": "tf8",
        "text": "Techfest’s workshops cover a wide range of topics including artificial intelligence, renewable energy, and space technology.",
    },
    {
        "_id": "tf9",
        "text": "Participants can also attend career guidance sessions and networking events with industry experts during Techfest.",
    },
    {
        "_id": "tf10",
        "text": "The event provides a platform for startups and innovators to showcase their products and ideas to investors and mentors.",
    },
]

response = index.upsert_records("__default__", records)

print("Upsert response:", response)