
import streamlit as st
import subprocess
import sys
import os
from pathlib import Path

# -----------------------------------------
# PROJECT CONFIGURATION
# -----------------------------------------

PROJECT_DIR = Path(__file__).resolve().parent
RAG_SCRIPT = PROJECT_DIR / "rag_answer.py"

MANUALS = [
    "Doosan.pdf",
    "Hyundai.pdf",
    "Volvo.pdf",
    "cargadora.pdf"
]

# -----------------------------------------
# STREAMLIT PAGE CONFIGURATION
# -----------------------------------------

st.set_page_config(
    page_title="Factory Intelligence Copilot",
    page_icon="🏭",
    layout="wide"
)

# -----------------------------------------
# HEADER
# -----------------------------------------

st.title("🏭 Factory Intelligence Copilot")

st.markdown(
    """
    ### AI-powered machine maintenance assistant

    Ask questions about machine manuals and get answers
    supported by the original manual and page number.
    """
)

st.divider()

# -----------------------------------------
# SIDEBAR
# -----------------------------------------

with st.sidebar:

    st.header("Machine Manual")

    selected_manual = st.selectbox(
        "Select a machine manual",
        MANUALS
    )

    st.divider()

    st.markdown("### Project Information")

    st.write("**System:** Retrieval-Augmented Generation")
    st.write("**Embedding Model:** all-MiniLM-L6-v2")
    st.write("**Manuals:** 4")
    st.write("**Chunks:** 11,272")

# -----------------------------------------
# QUESTION INPUT
# -----------------------------------------

st.subheader("Ask a maintenance question")

with st.form("question_form"):

    question = st.text_area(
        "Enter your question:",
        placeholder="Example: What does the engine oil pressure warning lamp indicate?",
        height=100
    )

    submit_button = st.form_submit_button(
        "🔍 Ask Copilot",
        use_container_width=True
    )

# -----------------------------------------
# PROCESS QUESTION
# -----------------------------------------

if submit_button:

    if not question.strip():

        st.warning("Please enter a question.")

    elif not RAG_SCRIPT.exists():

        st.error("rag_answer.py was not found in the project folder.")

    else:

        with st.spinner(
            "Analyzing the machine manual... Please wait."
        ):

            try:

                # Convert selected manual to console selection number
                manual_number = MANUALS.index(selected_manual) + 1

                # Prepare input for rag_answer.py
                input_data = (
                    f"{manual_number}\n"
                    f"{question.strip()}\n"
                )

                # -----------------------------------------
                # RUN RAG PROGRAM WITH UTF-8 ENCODING
                # -----------------------------------------

                result = subprocess.run(
                    [sys.executable, str(RAG_SCRIPT)],
                    input=input_data,
                    capture_output=True,
                    text=True,
                    encoding="utf-8",
                    errors="replace",
                    cwd=str(PROJECT_DIR),
                    timeout=900,
                    env={
                        **os.environ,
                        "PYTHONIOENCODING": "utf-8"
                    }
                )

                output = result.stdout

                # -----------------------------------------
                # CHECK FOR ERRORS
                # -----------------------------------------

                if result.returncode != 0:

                    st.error(
                        "The RAG program encountered an error."
                    )

                    if result.stderr:

                        st.code(
                            result.stderr[-4000:],
                            language="text"
                        )

                    if output:

                        st.text(
                            output[-4000:]
                        )

                # -----------------------------------------
                # EXTRACT FINAL ANSWER
                # -----------------------------------------

                elif "FINAL ANSWER" in output:

                    answer_section = output.split(
                        "FINAL ANSWER", 1
                    )[1]

                    if "SOURCES" in answer_section:

                        answer_text = answer_section.split(
                            "SOURCES", 1
                        )[0].strip()

                        source_section = answer_section.split(
                            "SOURCES", 1
                        )[1]

                        if "Question processing completed." in source_section:

                            source_text = source_section.split(
                                "Question processing completed.", 1
                            )[0].strip()

                        else:

                            source_text = source_section.strip()

                    else:

                        answer_text = answer_section.strip()
                        source_text = ""

                    # -----------------------------------------
                    # CLEAN ANSWER TEXT
                    # -----------------------------------------

                    # Remove decorative separator lines
                    answer_text = "\n".join(
                        line for line in answer_text.splitlines()
                        if line.strip() and not all(
                            char == "=" for char in line.strip()
                        )
                    ).strip()

                    # Remove decorative separator lines from sources
                    source_text = "\n".join(
                        line for line in source_text.splitlines()
                        if line.strip() and not all(
                            char == "=" for char in line.strip()
                        )
                    ).strip()

                    # Remove introductory sentence
                    answer_text = answer_text.replace(
                        "According to the selected machine manual:",
                        ""
                    ).strip()

                    # -----------------------------------------
                    # DISPLAY ANSWER
                    # -----------------------------------------

                    st.success(
                        "Answer generated successfully!"
                    )

                    st.subheader("💡 Answer")

                    st.markdown(answer_text)

                    # -----------------------------------------
                    # DISPLAY SOURCES
                    # -----------------------------------------

                    if source_text:

                        with st.expander(
                            "📚 View Source Manual and Pages",
                            expanded=True
                        ):

                            st.text(source_text)

                # -----------------------------------------
                # ANSWER EXTRACTION ERROR
                # -----------------------------------------

                else:

                    st.error(
                        "Could not extract the final answer "
                        "from the RAG program."
                    )

                    st.text(output[-4000:])

            # -----------------------------------------
            # TIMEOUT ERROR
            # -----------------------------------------

            except subprocess.TimeoutExpired:

                st.error(
                    "The request took too long. "
                    "Please try again."
                )

            # -----------------------------------------
            # UNEXPECTED ERROR
            # -----------------------------------------

            except Exception as e:

                st.error(
                    f"Unexpected error: {e}"
                )

# -----------------------------------------
# FOOTER
# -----------------------------------------

st.divider()

st.caption(
    "Factory Intelligence Copilot | AI-powered industrial maintenance"
)
