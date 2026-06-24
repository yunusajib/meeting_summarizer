import gradio as gr
import whisper
import difflib

# Load Whisper model (can use 'base', 'small', or 'tiny' for faster results)
model = whisper.load_model("small")

# Example text to read
EXPECTED_TEXT = "The cat sat on the mat."

def evaluate_reading(audio):
    # Transcribe audio
    result = model.transcribe(audio)
    transcript = result["text"].strip()
    
    # Compare transcript to expected text
    expected_words = EXPECTED_TEXT.lower().split()
    spoken_words = transcript.lower().split()
    
    # Calculate word-level diff
    sm = difflib.SequenceMatcher(None, expected_words, spoken_words)
    
    feedback = []
    correct_count = 0
    for opcode, i1, i2, j1, j2 in sm.get_opcodes():
        if opcode == 'equal':
            correct_count += (i2 - i1)
            feedback.append(f"<span style='color:green;'>{' '.join(expected_words[i1:i2])}</span>")
        elif opcode in ['replace', 'delete', 'insert']:
            feedback.append(f"<span style='color:red;'>{' '.join(expected_words[i1:i2])}</span>")
    
    score = (correct_count / len(expected_words)) * 100
    message = f"✨ You scored {score:.1f}% correct! Well done! ✨"
    
    # Return transcript, diff feedback, positive message
    return transcript, gr.Markdown(' '.join(feedback)), message

# Gradio interface
iface = gr.Interface(
    fn=evaluate_reading,
    inputs= gr.Audio(type="filepath", label="Speak your reading"),
    outputs=[
        gr.Textbox(label="Your Speech Transcript"),
        gr.HTML(label="Feedback"),
        gr.Textbox(label="Encouragement")
    ],
    title="AI Reading Companion",
    description=f"Read this aloud: **{EXPECTED_TEXT}**\n\nThis AI app will listen and give you feedback. Have fun!"
)

iface.launch()
