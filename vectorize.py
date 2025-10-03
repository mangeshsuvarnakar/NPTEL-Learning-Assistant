import os
import json
from pathlib import Path
from langchain.docstore.document import Document
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_ollama import OllamaEmbeddings
from langchain_community.vectorstores import Chroma


def load_json_documents(data_folder="data", json_filename=None):
        """
        Load and process JSON files from data folder
        """
        documents = []

        # Verify data folder exists
        if not os.path.exists(data_folder):
                print(f"❌ Data folder not found: {data_folder}")
                return documents 

        if json_filename:
                # Process specific JSON file
                json_path = os.path.join(data_folder, json_filename)
                if os.path.exists(json_path):
                        print(f"📄 Processing: {json_filename}")
                        documents.extend(process_json_file(json_path))
                else:
                        print(f"❌ JSON file not found: {json_filename}")
                        # Show available JSON files
                        json_files = [f for f in os.listdir(data_folder) if f.endswith('.json')]
                        if json_files:
                                print(f"💡 Available JSON files: {json_files}")
        else:
                # Process all JSON files in the folder
                json_files = [f for f in os.listdir(data_folder) if f.endswith('.json')]
                print(f"📄 Found {len(json_files)} JSON files to process")

                for filename in json_files:
                        json_path = os.path.join(data_folder, filename)
                        print(f"📄 Processing: {filename}")
                        documents.extend(process_json_file(json_path))

        return documents


def process_json_file(json_path):
        """
        Process a single JSON file and convert to documents
        """
        documents = []
        filename = os.path.basename(json_path)

        try:
                with open(json_path, "r", encoding="utf-8") as f:
                        data = json.load(f)

                # Handle different JSON structures
                if isinstance(data, list):
                        # JSON contains a list of items (like courses)
                        for idx, item in enumerate(data):
                                content = create_readable_content(item, idx)
                                documents.append(Document(
                                        page_content=content,
                                        metadata={
                                                "source": filename,
                                                "item_index": idx,
                                                "data_type": "json_item",
                                                "total_items": len(data)
                                        }
                                ))

                elif isinstance(data, dict):
                        # Handle nested structure with lists or single object
                        processed_items = 0

                        for key, value in data.items():
                                if isinstance(value, list):
                                        # Process list items
                                        for idx, item in enumerate(value):
                                                content = create_readable_content(item, idx, key)
                                                documents.append(Document(
                                                        page_content=content,
                                                        metadata={
                                                                "source": filename,
                                                                "category": key,
                                                                "item_index": idx,
                                                                "data_type": "json_nested_item",
                                                                "total_items": len(value)
                                                        }
                                                ))
                                                processed_items += 1
                                elif isinstance(value, dict):
                                        # Process nested object
                                        content = create_readable_content(value, 0, key)
                                        documents.append(Document(
                                                page_content=content,
                                                metadata={
                                                        "source": filename,
                                                        "category": key,
                                                        "data_type": "json_nested_object"
                                                }
                                        ))
                                        processed_items += 1
                                else:
                                        # Process simple key-value pairs
                                        content = f"{key}: {value}"
                                        documents.append(Document(
                                                page_content=content,
                                                metadata={
                                                        "source": filename,
                                                        "category": key,
                                                        "data_type": "json_simple_item"
                                                }
                                        ))
                                        processed_items += 1

                        # If no nested structures found, process as single object
                        if processed_items == 0:
                                content = create_readable_content(data, 0)
                                documents.append(Document(
                                        page_content=content,
                                        metadata={
                                                "source": filename,
                                                "data_type": "json_object"
                                        }
                                ))

                print(f"✅ Processed {len(documents)} documents from {filename}")

        except json.JSONDecodeError as e:
                print(f"❌ Invalid JSON format in {json_path}: {e}")
        except Exception as e:
                print(f"⚠️ Error processing {json_path}: {e}")

        return documents


def create_readable_content(item, index=0, category=None):
        """
        Convert JSON item to readable text format optimized for vectorization
        """
        if isinstance(item, dict):
                readable_parts = []

                # Add category if provided
                if category:
                        readable_parts.append(f"Category: {category}")

                # Add index for identification
                readable_parts.append(f"Item Index: {index}")

                # Process dictionary items with better formatting
                for key, value in item.items():
                        if isinstance(value, (dict, list)):
                                # Convert complex types to formatted JSON
                                formatted_value = json.dumps(value, indent=2, ensure_ascii=False)
                                readable_parts.append(f"{key}:\n{formatted_value}")
                        elif isinstance(value, str) and len(value) > 100:
                                # Add line breaks for long text content
                                readable_parts.append(f"{key}: {value}")
                        else:
                                readable_parts.append(f"{key}: {value}")

                return "\n".join(readable_parts)
        else:
                return str(item)


def split_documents(documents, chunk_size=1000, chunk_overlap=200):
        """
        Split documents into chunks optimized for course data
        """
        splitter = RecursiveCharacterTextSplitter(
                chunk_size=chunk_size,
                chunk_overlap=chunk_overlap,
                separators=["\n\n", "\n", ": ", ". ", " ", ""],
                keep_separator=True
        )

        chunks = splitter.split_documents(documents)
        print(f"🧩 Split {len(documents)} documents into {len(chunks)} chunks")
        return chunks


def create_vector_store(chunks, data_folder="data", collection_name="course_data"):
        """
        Create and persist ChromaDB vector store in the data folder
        """
        try:
                # Create vector database directory inside data folder
                vector_db_path = os.path.join(data_folder, "vector_db")

                # Ensure the directory exists
                os.makedirs(vector_db_path, exist_ok=True)

                print(f"🔧 Initializing Ollama embeddings...")
                embeddings = OllamaEmbeddings(model="llama3")

                print(f"🔮 Creating ChromaDB vector store...")
                vectordb = Chroma.from_documents(
                        documents=chunks,
                        embedding=embeddings,
                        persist_directory=vector_db_path,
                        collection_name=collection_name
                )

                # Persist the database
                vectordb.persist()

                print(f"✅ Successfully stored {len(chunks)} chunks in ChromaDB")
                print(f"📂 Database location: {vector_db_path}")
                print(f"🏷️ Collection name: {collection_name}")

                return vectordb, vector_db_path

        except Exception as e:
                print(f"❌ Error creating vector store: {e}")
                return None, None


def load_existing_vector_store(data_folder="data", collection_name="course_data"):
        """
        Load existing ChromaDB vector store from data folder
        """
        try:
                vector_db_path = os.path.join(data_folder, "vector_db")

                if not os.path.exists(vector_db_path):
                        print(f"❌ Vector database not found at: {vector_db_path}")
                        return None

                embeddings = OllamaEmbeddings(model="llama3")
                vectordb = Chroma(
                        persist_directory=vector_db_path,
                        embedding_function=embeddings,
                        collection_name=collection_name
                )

                print(f"✅ Loaded existing vector store from: {vector_db_path}")
                return vectordb

        except Exception as e:
                print(f"❌ Error loading vector store: {e}")
                return None


def query_vector_store(query, data_folder="data", collection_name="course_data", k=5):
        """
        Query the vector store with similarity search
        """
        try:
                vector_db_path = os.path.join(data_folder, "vector_db")
                embeddings = OllamaEmbeddings(model="llama3")

                vectordb = Chroma(
                        persist_directory=vector_db_path,
                        embedding_function=embeddings,
                        collection_name=collection_name
                )

                results = vectordb.similarity_search(query, k=k)
                return results

        except Exception as e:
                print(f"❌ Error querying vector store: {e}")
                return []


def vectorize_json_data(data_folder="data", json_filename=None, collection_name="course_data",
                        chunk_size=800, chunk_overlap=100, force_recreate=False):
        """
        Main function to vectorize JSON data and store in data folder

        Args:
            data_folder (str): Path to data folder
            json_filename (str): Specific JSON file to process (None for all JSON files)
            collection_name (str): Name for ChromaDB collection
            chunk_size (int): Size of text chunks
            chunk_overlap (int): Overlap between chunks
            force_recreate (bool): Whether to recreate existing vector store

        Returns:
            tuple: (vectordb, vector_db_path) or (None, None) if failed
        """
        vector_db_path = os.path.join(data_folder, "vector_db")

        # Check if vector store already exists
        if os.path.exists(vector_db_path) and not force_recreate:
                print(f"📚 Vector database already exists at: {vector_db_path}")
                response = input("Do you want to recreate it? (y/N): ").strip().lower()
                if response != 'y':
                        vectordb = load_existing_vector_store(data_folder, collection_name)
                        return vectordb, vector_db_path if vectordb else (None, None)

        print("🚀 Starting JSON vectorization process...")
        print(f"📂 Data folder: {data_folder}")
        print(f"📄 JSON file: {json_filename or 'All JSON files'}")
        print(f"🏷️ Collection: {collection_name}")

        # Step 1: Load JSON documents
        docs = load_json_documents(data_folder, json_filename)

        if not docs:
                print("❌ No documents loaded. Please check your JSON files.")
                return None, None

        print(f"📄 Successfully loaded {len(docs)} documents")

        # Step 2: Split documents into chunks
        chunks = split_documents(docs, chunk_size=chunk_size, chunk_overlap=chunk_overlap)

        if not chunks:
                print("❌ No chunks created from documents.")
                return None, None

        # Step 3: Create and store vector embeddings
        vectordb, vector_db_path = create_vector_store(chunks, data_folder, collection_name)

        if vectordb:
                print("🎉 Vectorization completed successfully!")
                print(f"💾 Vector database available at: {vector_db_path}")
                return vectordb, vector_db_path
        else:
                return None, None


def batch_vectorize_multiple_files(data_folder="data", file_list=None, collection_name="course_data"):
        """
        Vectorize multiple specific JSON files
        """
        if not file_list:
                print("❌ No file list provided")
                return None, None

        all_docs = []

        for filename in file_list:
                print(f"📄 Processing batch file: {filename}")
                docs = load_json_documents(data_folder, filename)
                all_docs.extend(docs)

        if not all_docs:
                print("❌ No documents loaded from batch files")
                return None, None

        print(f"📄 Total documents from batch: {len(all_docs)}")
        chunks = split_documents(all_docs)
        return create_vector_store(chunks, data_folder, collection_name)


# === Main Execution ===
if __name__ == "__main__":
        # Configuration - Vectorize only your specific JSON file
        data_folder = "data"
        json_filename = "courses_details_20250806_125912.json"  # YOUR SPECIFIC FILE
        collection_name = "course_data"

        print("🎯 NPTEL Course Vectorization")
        print("=" * 50)
        print(f"📂 Data folder: {data_folder}")
        print(f"📄 Target file: {json_filename}")
        print(f"🏷️ Collection: {collection_name}")
        print("=" * 50)

        # Run vectorization for your specific file
        print("\n🚀 Starting vectorization for your specific JSON file...")

        vectordb, vector_db_path = vectorize_json_data(
                data_folder=data_folder,
                json_filename=json_filename,  # Process only this specific file
                collection_name=collection_name,
                chunk_size=800,
                chunk_overlap=100,
                force_recreate=False  # Set to True if you want to recreate existing vector DB
        )

        if vectordb and vector_db_path:
                print("\n" + "=" * 60)
                print("🎉 VECTORIZATION COMPLETED SUCCESSFULLY!")
                print("=" * 60)
                print(f"📄 Processed file: {json_filename}")
                print(f"💾 Vector database created at: {vector_db_path}")
                print(f"🏷️ Collection name: {collection_name}")

                # Optional: Test the vectorization with sample queries
                print("\n🔍 Testing vectorization with sample queries...")

                test_queries = [
                        "python programming course",
                        "machine learning",
                        "data structures algorithms"
                ]

                for i, test_query in enumerate(test_queries, 1):
                        print(f"\nTest {i}: '{test_query}'")
                        test_results = query_vector_store(
                                query=test_query,
                                data_folder=data_folder,
                                collection_name=collection_name,
                                k=2
                        )

                        if test_results:
                                print(f"   ✅ Found {len(test_results)} relevant results")
                                for j, result in enumerate(test_results, 1):
                                        preview = result.page_content[:100].replace('\n', ' ')
                                        print(f"      {j}. {preview}...")
                        else:
                                print(f"   ⚠️ No results found")

                print("\n" + "=" * 60)
                print("✅ Your vector database is ready for use!")
                print("✅ You can now run your Streamlit app or RAG system.")
                print("=" * 60)

        else:
                print("\n" + "=" * 60)
                print("❌ VECTORIZATION FAILED")
                print("=" * 60)
                print("Please check the error messages above and try again.")
                print("Make sure:")
                print("  1. Your JSON file exists in the data folder")
                print("  2. Ollama is running with llama3 model")
                print("  3. You have write permissions to the data folder")
