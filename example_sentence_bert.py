from sentence_transformers import SentenceTransformer, util

# Load pretrained model (optimized for semantic similarity)
model = SentenceTransformer('all-MiniLM-L6-v2')

# Encode questions
q1 = "To model the visual cortex with deep SNNs for the first time, and to explore the biological visual cortex by comparing the results with state-of-the-art deep CNNs and ViTs."
q2 = "To model the visual cortex with deep Spiking Neural Networks (SNNs) for the first time, and to explore the visual processing mechanisms of macaque and mouse visual systems by comparing SNNs with state-of-the-art deep CNNs and Vi "
q3 = "To model the visual pathways of macaque and mouse using deep spiking neural networks and compare their performance with state-of-the-art deep CNNs and ViTs, in order to better understand the functional hierarchy and mechanisms of the visual system."
emb1 = model.encode(q1, convert_to_tensor=True)
emb2 = model.encode(q2, convert_to_tensor=True)
emb3 = model.encode(q3, convert_to_tensor=True)

# Compute cosine similarity
similarity12 = util.cos_sim(emb1, emb2)
similarity13 = util.cos_sim(emb1, emb3)
print(f"1 and 2: {similarity12.item()}")
print(f"1 and 3: {similarity13.item()}")
