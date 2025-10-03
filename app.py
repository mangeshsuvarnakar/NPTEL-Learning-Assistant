import streamlit as st
import sys
import os
from pathlib import Path

# Add parent directory to path to import main.py
sys.path.append(str(Path(__file__).parent.parent))

# Import backend functionality from main.py
try:
        import main
except ImportError as e:
        st.error(f"❌ Could not import main.py: {e}")
        st.info("Make sure main.py is in the parent directory of this app.py file")
        st.stop()

# Initialize session state
if "recent_queries" not in st.session_state:
        st.session_state.recent_queries = []

if "system_initialized" not in st.session_state:
        st.session_state.system_initialized = False

if "initialization_attempted" not in st.session_state:
        st.session_state.initialization_attempted = False

# Streamlit UI Configuration
st.set_page_config(
        page_title="NPTEL Course Assistant",
        page_icon="🤖",
        layout="wide"
)

# Header
st.markdown("# NPTEL Smart Course Assistant 🤖")
st.markdown("Ask questions about NPTEL courses and receive answers grounded in official syllabi (powered by Llama-3).")

# Initialize system if not done
if not st.session_state.initialization_attempted:
        st.session_state.initialization_attempted = True

        with st.spinner("🔧 Initializing system..."):
                if main.initialize_system():
                        st.session_state.system_initialized = True
                        st.success("✅ System initialized successfully!")
                else:
                        st.session_state.system_initialized = False
                        st.error("❌ System initialization failed!")
                        st.info("Please ensure:")
                        st.info("1. Run vectorize.py first to create the vector database")
                        st.info("2. Ollama is running with llama3:latest model")
                        st.info("3. Vector database exists in data/vector_db/")

# Get system status
if st.session_state.system_initialized:
        status = main.get_system_status()
else:
        status = {
                "is_initialized": False,
                "ollama_model": "Not initialized",
                "course_details_count": 0,
                "vector_db_exists": False,
                "data_dir": "Not found"
        }

# Stop execution if system is not ready
if not st.session_state.system_initialized:
        st.stop()

# Create main layout
sidebar, main_col = st.columns([1, 2])

with sidebar:
        st.markdown("#### 🕑 Recent Queries")
        if st.session_state.recent_queries:
                for i, q in enumerate(st.session_state.recent_queries[-5:][::-1]):
                        if st.button(f"🔄 {q[:30]}...", key=f"rerun_{i}_{hash(q)}", help=q):
                                st.session_state.user_query = q
                                st.rerun()
        else:
                st.write("No recent queries yet.")

        st.divider()

        # System Status
        st.markdown("#### 🔧 System Status")
        if status["is_initialized"]:
                st.success("✅ System Ready")
        else:
                st.error("❌ System Not Ready")

        st.info(f"🤖 Model: {status['ollama_model']}")
        st.info(f"📚 Courses: {status['course_details_count']} loaded")
        st.info(f"📂 Vector DB: {'✅' if status['vector_db_exists'] else '❌'}")

        # Clear history button
        if st.button("🗑️ Clear History"):
                st.session_state.recent_queries = []
                st.rerun()

        # Refresh system button
        if st.button("🔄 Refresh System"):
                st.session_state.initialization_attempted = False
                st.session_state.system_initialized = False
                st.rerun()

with main_col:
        # Main query input
        query = st.text_input(
                "Your question for the NPTEL assistant:",
                key="user_query",
                placeholder="e.g., 'Tell me about Python programming courses'",
                help="Ask questions about NPTEL courses and get AI-powered answers"
        )

        # Action buttons
        col1, col2 = st.columns([1, 1])
        with col1:
                search_button = st.button("🔍 Search Courses", type="primary")
        with col2:
                regenerate = st.button("🔄 Regenerate Answer")

        # Process query
        if query or regenerate or search_button:
                current_query = query or (
                        st.session_state.recent_queries[-1] if st.session_state.recent_queries else "")

                if not current_query:
                        st.warning("Please enter a question first.")
                else:
                        # Add to recent queries
                        if current_query not in st.session_state.recent_queries:
                                st.session_state.recent_queries.append(current_query)

                        # Search for relevant courses using main.py backend
                        with st.spinner("🔍 Searching your vectorized course database..."):
                                try:
                                        results = main.search_courses(current_query, k=5)
                                except Exception as e:
                                        st.error(f"Search failed: {e}")
                                        results = []

                        if not results:
                                st.warning("No relevant courses found in your database.")
                                st.info("Try rephrasing your question or using different keywords.")
                        else:
                                # Generate answer using main.py backend
                                with st.spinner("🤖 Generating response with Ollama..."):
                                        try:
                                                answer = main.generate_answer(current_query, results)
                                        except Exception as e:
                                                answer = f"[Error generating answer: {e}]"

                                # Display Results
                                st.subheader("LLM-generated Answer ✨")
                                if answer and not answer.startswith("[Ollama error") and not answer.startswith(
                                        "[Error"):
                                        st.success(answer, icon="✳️")
                                else:
                                        st.error(f"Failed to generate answer: {answer}")
                                        st.info("Please check that Ollama is running and llama3:latest model is available")

                                st.caption(
                                        f"Answer generated using {len(results)} context courses from your vector database.")

                                # Show context courses used by the LLM
                                with st.expander(f"📚 See Context Courses Used by the LLM ({len(results)} courses)"):
                                        if results:
                                                for i, r in enumerate(results, 1):
                                                        st.markdown(f"**{i}. [{r['title']}]({r['url']})**")
                                                        if r["syllabus"]:
                                                                # Show preview of syllabus content
                                                                syllabus_preview = r["syllabus"][:400] + (
                                                                        " ..." if len(r["syllabus"]) > 400 else "")
                                                                st.write(syllabus_preview)
                                                        else:
                                                                st.write("No syllabus content available")

                                                        # Show metadata if available
                                                        st.caption(f"Source: {r.get('source', 'Unknown')}")
                                                        st.divider()
                                        else:
                                                st.write("No context courses were retrieved for this query.")

                                # Show search statistics
                                with st.expander("📊 Search Statistics"):
                                        st.write(f"**Query:** {current_query}")
                                        st.write(f"**Results found:** {len(results)}")
                                        st.write(f"**Model used:** {status['ollama_model']}")
                                        st.write(f"**Collection:** {status.get('collection_name', 'course_data')}")

                                st.divider()

                                # Copy answer functionality
                                if st.button("📋 Copy Answer"):
                                        st.code(answer, language="text")
                                        st.info("Answer copied to display above 👆")

# Usage instructions
with st.expander("ℹ️ How to Use This Assistant"):
        st.markdown("""
    **This assistant uses your ChromaDB vector database to answer questions about NPTEL courses.**

    **🔍 Features:**
    - **Semantic Search**: Finds relevant courses using AI embeddings from your vector database
    - **AI Responses**: Generates answers using your local Ollama llama3:latest model
    - **Source Attribution**: Shows which courses were used to generate answers
    - **Query History**: Access recent queries from the sidebar
    - **Offline Operation**: Everything runs locally on your machine

    **💡 Example Questions:**
    - "What Python programming courses are available?"
    - "Tell me about machine learning courses"
    - "Which courses cover data structures and algorithms?"
    - "I want to learn web development, what courses do you recommend?"
    - "Compare different computer science courses"
    - "What are the prerequisites for advanced courses?"

    **⚠️ Important Notes:**
    - This assistant only uses information from your vectorized course database
    - If no relevant courses are found, it will tell you clearly
    - All processing happens locally using your Ollama installation
    - The system reads from data/vector_db/ created by your vectorize.py script
    """)

# Advanced options
with st.expander("⚙️ Advanced Options"):
        st.markdown("**System Information:**")
        if st.checkbox("Show System Debug Info"):
                st.json(status)

        st.markdown("**Actions:**")
        col1, col2 = st.columns([1, 1])

        with col1:
                if st.button("🧪 Test System"):
                        with st.spinner("Testing system..."):
                                try:
                                        test_results = main.search_courses("test query", k=2)
                                        if test_results:
                                                st.success(f"✅ System test passed! Found {len(test_results)} results")
                                        else:
                                                st.warning("⚠️ System test: No results found")
                                except Exception as e:
                                        st.error(f"❌ System test failed: {e}")

        with col2:
                if st.button("📊 Show Statistics"):
                        st.write(f"**Total queries this session:** {len(st.session_state.recent_queries)}")
                        st.write(f"**System status:** {'✅ Ready' if status['is_initialized'] else '❌ Not Ready'}")
                        st.write(f"**Vector database:** {'✅ Available' if status['vector_db_exists'] else '❌ Missing'}")

# Footer
st.divider()
st.markdown(
        "**Powered by:** ChromaDB + Ollama | **Backend:** main.py | **Frontend:** Streamlit",
        help="All model operations are handled by main.py backend module"
)

# Additional footer info
col1, col2, col3 = st.columns([1, 1, 1])
with col1:
        st.caption("🔒 Runs completely offline")
with col2:
        st.caption("🚀 Powered by local AI models")
with col3:
        st.caption("📚 Uses your vector database")

# Session state debug (only for development)
if st.sidebar.checkbox("🐛 Debug Mode"):
        st.sidebar.markdown("#### Session State")
        st.sidebar.write(f"Initialized: {st.session_state.system_initialized}")
        st.sidebar.write(f"Queries: {len(st.session_state.recent_queries)}")
        st.sidebar.write(
                f"Recent: {st.session_state.recent_queries[-1] if st.session_state.recent_queries else 'None'}")
