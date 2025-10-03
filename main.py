import os
import json
import subprocess
from pathlib import Path
from langchain_ollama import OllamaEmbeddings
from langchain_community.vectorstores import Chroma


# --- Configuration ---
def find_data_directory():
        """Find data directory containing vector_db"""
        current_dir = Path(__file__).parent
        possible_paths = [
                current_dir / "data",
                current_dir.parent / "data",
                current_dir / "../data",
                Path.cwd() / "data"
        ]

        for path in possible_paths:
                if (path / "vector_db").exists():
                        return str(path.resolve())
        return None


DATA_DIR = find_data_directory()
if DATA_DIR:
        VECTOR_DB_PATH = os.path.join(DATA_DIR, 'vector_db')
        DETAILS_PATH = os.path.join(DATA_DIR, 'courses_details.json')
else:
        VECTOR_DB_PATH = None
        DETAILS_PATH = None

TOP_K = 5
OLLAMA_MODEL = "llama3:latest"
COLLECTION_NAME = "course_data"


class NPTELCourseAssistant:
        """Main class handling all model operations"""

        def __init__(self):
                self.vectorstore = None
                self.course_details = {}
                self.is_initialized = False

        def initialize(self):
                """Initialize the system"""
                try:
                        if not self._check_requirements():
                                return False

                        self.vectorstore = self._load_vector_store()
                        if not self.vectorstore:
                                return False

                        self.course_details = self._load_course_details()
                        self.is_initialized = True
                        return True

                except Exception as e:
                        print(f"❌ Initialization failed: {e}")
                        return False

        def _check_requirements(self):
                """Check if vector DB and Ollama are available"""
                if not VECTOR_DB_PATH or not os.path.exists(VECTOR_DB_PATH):
                        print(f"❌ Vector database not found at: {VECTOR_DB_PATH}")
                        print("💡 Run vectorize.py first to create the vector database")
                        return False

                try:
                        result = subprocess.run(["ollama", "list"], capture_output=True, text=True, timeout=10)
                        if result.returncode != 0:
                                print("❌ Ollama not accessible")
                                return False

                        if OLLAMA_MODEL.split(':')[0] not in result.stdout:
                                print(f"⚠️ Warning: {OLLAMA_MODEL} not found in ollama list")

                        return True
                except Exception as e:
                        print(f"❌ Ollama not found: {e}")
                        return False

        def _load_vector_store(self):
                """Load ChromaDB vector store"""
                try:
                        print(f"📚 Loading vector store from: {VECTOR_DB_PATH}")
                        embeddings = OllamaEmbeddings(model="llama3")  # Use "llama3" for embeddings

                        vectorstore = Chroma(
                                persist_directory=VECTOR_DB_PATH,
                                embedding_function=embeddings,
                                collection_name=COLLECTION_NAME
                        )

                        # Test the vector store
                        test_results = vectorstore.similarity_search("test", k=1)
                        print(f"✅ Vector store loaded with {len(test_results)} test result")
                        return vectorstore

                except Exception as e:
                        print(f"❌ Error loading vector store: {e}")
                        return None

        def _load_course_details(self):
                """Load course details if available"""
                if not DETAILS_PATH or not os.path.exists(DETAILS_PATH):
                        print(f"⚠️ Course details not found at: {DETAILS_PATH} (optional)")
                        return {}

                try:
                        with open(DETAILS_PATH, "r", encoding="utf-8") as f:
                                details = json.load(f)

                        if isinstance(details, list):
                                course_details = {course.get('url', f'course_{i}'): course for i, course in
                                                  enumerate(details) if isinstance(course, dict)}
                        elif isinstance(details, dict):
                                course_details = {details.get('url', 'course_0'): details}
                        else:
                                course_details = {}

                        print(f"✅ Loaded {len(course_details)} course detail entries")
                        return course_details

                except Exception as e:
                        print(f"⚠️ Could not load course details: {e}")
                        return {}

        def search_courses(self, question, k=TOP_K):
                """Search for relevant courses"""
                if not self.is_initialized:
                        print("❌ System not initialized")
                        return []

                try:
                        results = self.vectorstore.similarity_search(query=question, k=k)
                        formatted_results = []

                        for doc in results:
                                source = doc.metadata.get('source', 'Unknown')
                                content = doc.page_content
                                category = doc.metadata.get('category', 'General')

                                # Format to match original structure with title, url, syllabus
                                course_title = f"Course from {source}"
                                url = "#"

                                # Try to get better title/URL from course_details
                                for course_url, course_info in self.course_details.items():
                                        if isinstance(course_info, dict):
                                                if (source in str(course_info) or
                                                        any(keyword in content.lower() for keyword in
                                                            str(course_info.get('title', '')).lower().split()[:3] if
                                                            course_info.get('title'))):
                                                        course_title = course_info.get('title', course_title)
                                                        url = course_url
                                                        break

                                # Extract title from content if no match found
                                if course_title == f"Course from {source}":
                                        content_lines = content.split('\n')
                                        for line in content_lines:
                                                if any(keyword in line.lower() for keyword in
                                                       ['title:', 'course:', 'name:']):
                                                        potential_title = line.split(':', 1)[-1].strip()
                                                        if 10 < len(potential_title) < 100:
                                                                course_title = potential_title
                                                                break

                                formatted_results.append({
                                        "title": course_title,
                                        "url": url,
                                        "syllabus": content
                                })

                        return formatted_results

                except Exception as e:
                        print(f"❌ Search error: {e}")
                        return []

        def generate_answer(self, question, search_results):
                """Generate answer using Ollama"""
                try:
                        # Create context block EXACTLY like the original format
                        context_block = "\n\n---\n\n".join(
                                f"{r['title']} ({r['url']}):\n{r['syllabus'][:1000]}"
                                for r in search_results if r["syllabus"]
                        )

                        # Use the EXACT same prompt format as specified
                        if context_block.strip():
                                prompt = (
                                        "You are an expert teaching assistant for NPTEL, India's leading provider of university-level MOOCs.\n\n"
    "Below is the official NPTEL course content, including PDF titles, PDF links, YouTube links, and transcripts. "
    "Use ONLY this information to answer the user's question—do not rely on outside or general knowledge.\n\n"
    f"Course Transcript:\n{context_block}\n\n"
    f"User question: {question}\n\n"
    "Instructions:\n"
    "1. Start your answer with a **concise, theory-based summary** of the relevant content, written in your own words.\n"
    "2. Then provide a **References** section.\n"
    "3. In the References section:\n"
    "   - Show the **PDF title** as a clickable markdown link to the PDF (e.g., [Introduction to Data Analytics](PDF_URL)).\n"
    "   - Provide the YouTube link as a clickable markdown link (e.g., [Watch on YouTube](YOUTUBE_URL)).\n"
    "4. If multiple references apply, list each as a separate bullet point.\n"
    "5. Do NOT include anything outside the summary and references.\n"
    "6. If no relevant content is found in the transcript, reply EXACTLY: 'No relevant NPTEL course found for this query.'"
)        
                        else:
                                prompt = (
                                        "You are an assistant for NPTEL courses.\n\n"
                                        "No course syllabi matched the user's question, so you cannot answer.\n\n"
                                        f"User question: {question}\n\n"
                                        "Instructions:\n"
                                        "- Reply: 'No relevant NPTEL course found for this query.'"
                                )


                        # Call Ollama
                        result = subprocess.run(
                                ["ollama", "run", OLLAMA_MODEL],
                                input=prompt,
                                capture_output=True,
                                text=True,
                                timeout=120
                        )

                        if result.returncode != 0:
                                return f"[Ollama error: Process failed with code {result.returncode}]"

                        response = result.stdout.strip()
                        if not response:
                                return "[Ollama error: Empty response received]"

                        return response

                except subprocess.TimeoutExpired:
                        return "[Ollama error: Request timed out]"
                except FileNotFoundError:
                        return "[Ollama error: Command not found - please install Ollama]"
                except Exception as e:
                        return f"[Ollama error: {str(e)}]"

        def get_system_status(self):
                """Get system status information"""
                return {
                        "data_dir": DATA_DIR,
                        "vector_db_path": VECTOR_DB_PATH,
                        "vector_db_exists": os.path.exists(VECTOR_DB_PATH) if VECTOR_DB_PATH else False,
                        "course_details_count": len(self.course_details),
                        "is_initialized": self.is_initialized,
                        "ollama_model": OLLAMA_MODEL,
                        "collection_name": COLLECTION_NAME
                }


# Global instance
assistant = NPTELCourseAssistant()


# Functions for external use (called by app.py)
def initialize_system():
        """Initialize the NPTEL course assistant"""
        return assistant.initialize()


def search_courses(question, k=TOP_K):
        """Search for courses related to the question"""
        return assistant.search_courses(question, k)


def generate_answer(question, search_results):
        """Generate answer using Ollama model"""
        return assistant.generate_answer(question, search_results)


def get_system_status():
        """Get current system status"""
        return assistant.get_system_status()


def is_system_ready():
        """Check if system is ready"""
        return assistant.is_initialized


def test_system():
        """Quick test function"""
        if not initialize_system():
                return False

        test_results = search_courses("python programming", k=2)
        return len(test_results) > 0


# Backend module - no CLI interface
if __name__ == "__main__":
        print("🎯 NPTEL Course Assistant Backend Module")
        print("📚 This handles all model operations and vector database access")
        print(f"🤖 Model: {OLLAMA_MODEL}")
        print(f"🏷️ Collection: {COLLECTION_NAME}")
        print("-" * 60)

        # Just initialize and show status - NO interactive input
        print("🔧 Initializing system...")
        if initialize_system():
                print("✅ System initialized successfully!")

                # Show system status
                status = get_system_status()
                print(f"📂 Data directory: {status['data_dir']}")
                print(f"📊 Vector DB: {'✅ Found' if status['vector_db_exists'] else '❌ Not found'}")
                print(f"📚 Course details: {status['course_details_count']} entries")
                print(f"🔧 System ready: {'✅ Yes' if status['is_initialized'] else '❌ No'}")

                print("\n" + "=" * 60)
                print("💡 Backend module is ready!")
                print("💡 Use: streamlit run frontend/app.py")
                print("💡 All user interactions happen in the Streamlit web interface")
                print("=" * 60)

        else:
                print("❌ System initialization failed")
                print("💡 Please run vectorize.py first to create the vector database")
                print("💡 Make sure Ollama is running with llama3:latest model")
