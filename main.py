from langchain_community.document_loaders import PyMuPDFLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langchain.chains.question_answering import load_qa_chain
from langchain.prompts import PromptTemplate
from langchain_huggingface import HuggingFaceEmbeddings, HuggingFaceEndpoint

# === Step 1: Load PDF ===
print(">>> Starting script...")
pdf_path = r"C:\Users\CHAITALI JAIN\Desktop\ai_project\BAJHLIP23020V012223.pdf"
loader = PyMuPDFLoader(pdf_path)
pages = loader.load()
print(f">>> Loaded {len(pages)} pages")

# === Step 2: Split text ===
text_splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
chunks = text_splitter.split_documents(pages)
print(f">>> Split into {len(chunks)} chunks")

# === Step 3: Embeddings (using HuggingFace) ===
print(">>> Creating embeddings...")
embedding = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")

# === Step 4: FAISS Index ===
vectordb = FAISS.from_documents(chunks, embedding)
print(">>> Embeddings stored in FAISS index.")

# === Step 5: Load LLM ===
llm = HuggingFaceEndpoint(
    repo_id="google/flan-t5-base",
    task="text2text-generation",
    huggingfacehub_api_token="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"
)

# === Step 6: Create QA Chain ===
prompt_template = """Use the following context to answer the question:
{context}

Question: {question}
Answer:"""
PROMPT = PromptTemplate(template=prompt_template, input_variables=["context", "question"])
qa_chain = load_qa_chain(llm, chain_type="stuff", prompt=PROMPT)

# === Step 7: Ask Questions in Loop ===
while True:
    query = input("\nAsk a question (type 'exit' to quit): ")
    if query.lower() in ['exit', 'quit']:
        print(">>> Exiting.")
        break

    docs = vectordb.similarity_search(query, k=3)
    result = qa_chain.run(input_documents=docs, question=query)
    print("Answer:", result)
    print(">>> Question answered.")
