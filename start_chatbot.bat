@echo off
echo 🏥 Starting Healthcare Chatbot...
echo.

REM Check if virtual environment exists
if not exist "chatbot_env" (
    echo ❌ Virtual environment not found!
    echo Please run setup_chatbot.bat first.
    pause
    exit /b
)

REM Activate virtual environment
call chatbot_env\Scripts\activate

REM Check if main file exists
if not exist "beginner_healthcare_chatbot.py" (
    echo ❌ Chatbot file not found!
    echo Please make sure beginner_healthcare_chatbot.py is in this folder.
    pause
    exit /b
)

echo ✅ Environment activated
echo 🚀 Starting chatbot...
echo.
echo Your chatbot will open in your web browser
echo Press Ctrl+C to stop the chatbot
echo.

streamlit run beginner_healthcare_chatbot.py

pause
