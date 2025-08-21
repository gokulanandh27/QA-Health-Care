@echo off
echo 🏥 Healthcare Chatbot Setup
echo.

REM Check Python installation
python --version >nul 2>&1
if %errorlevel% neq 0 (
    echo ❌ Python not found!
    echo Please install Python from https://www.python.org/downloads/
    echo Make sure to check "Add Python to PATH"
    pause
    exit /b
)

echo ✅ Python found
echo.

REM Create virtual environment
echo 📦 Creating virtual environment...
python -m venv chatbot_env

REM Activate virtual environment
echo 🔌 Activating virtual environment...
call chatbot_env\Scripts\activate

REM Install packages
echo 📚 Installing required packages...
echo This may take a few minutes...
echo.

pip install streamlit
pip install langchain
pip install openai
pip install PyPDF2
pip install faiss-cpu
pip install python-dotenv
pip install tiktoken

echo.
echo ✅ Setup complete!
echo.
echo 🎯 Next steps:
echo 1. Get your OpenAI API key from: https://platform.openai.com/api-keys
echo 2. Make sure beginner_healthcare_chatbot.py is in this folder
echo 3. Run start_chatbot.bat to launch the application
echo.
pause
