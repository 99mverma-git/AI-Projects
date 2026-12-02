from chunking import split_text

sample_text = "ABCDEFGHIJKLMNOPQRSTUVWXYZ" * 50

chunks = split_text(
    sample_text,
    chunk_size=100,
    chunk_overlap=20
)

print("Total chunks:", len(chunks))

for index, chunk in enumerate(chunks):
    print(f"\nChunk {index + 1}")
    print("Length:", len(chunk))
    print("Content:", chunk)