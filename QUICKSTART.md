# Quick Start Guide - Voice Assistant Command Understanding System

## 🚀 Get Started in 3 Minutes

### Step 1: Install Dependencies

```bash
# Navigate to project directory
cd "c:\Users\study\OneDrive\Desktop\try new\projects\4"

# Install Python packages
pip install -r requirements.txt
```

### Step 2: Start the Backend Server

```bash
# Run the FastAPI server
python backend/main.py
```

You should see:
```
Starting Voice Assistant Command Understanding System v1.0.0
Initializing NLU Engine...
Application started successfully!
API available at http://0.0.0.0:8000
Documentation at http://0.0.0.0:8000/docs
```

### Step 3: Open the Web UI

Simply open `frontend/index.html` in your web browser.

The UI will automatically connect to the backend server.

---

## ✨ Try Your First Command

1. **Type a command** in the text area:
   ```
   what's in front of me
   ```

2. **Click "Process Command"**

3. **See the results:**
   - Intent: `object_detect`
   - Confidence: ~85%
   - Slots: `{direction: "front"}`
   - Action Result: Detected objects with details

---

## 🎯 Example Commands to Try

### Object Detection
- "what's in front of me"
- "detect a chair on the left"
- "what do you see"

### Text Reading
- "read the text on the screen"
- "read this document"
- "what does the sign say"

### Contact Calling
- "call mom"
- "phone john on mobile"
- "dial sarah"

### Face Recognition
- "remember this is john"
- "add sarah as a friend"
- "save this person as mike"

---

## 📖 Explore the Features

### 1. Voice Input
Click the "Voice Input" button and speak your command (Chrome/Edge only)

### 2. View Statistics
See real-time metrics:
- Total commands processed
- Success rate
- Average processing time
- Intent distribution

### 3. Command History
View your recent commands with timestamps and results

### 4. API Documentation
Visit http://localhost:8000/docs for interactive API documentation

---

## 🔧 Troubleshooting

**Backend won't start?**
- Make sure you installed all dependencies: `pip install -r requirements.txt`
- Check if port 8000 is available

**UI shows "Disconnected"?**
- Ensure the backend server is running
- Check the browser console for errors

**Voice input not working?**
- Use Chrome or Edge browser
- Allow microphone permissions when prompted

---

## 📚 Next Steps

1. **Read the full README.md** for detailed documentation
2. **Explore the API** at http://localhost:8000/docs
3. **Check the walkthrough.md** for system architecture and testing results
4. **Customize intents** by editing `backend/schemas.py`
5. **Train models** when you have labeled data

---

## 🎉 You're Ready!

The system is now running and ready to process voice commands. Enjoy testing the NLU capabilities!

For questions or issues, refer to the comprehensive README.md file.
