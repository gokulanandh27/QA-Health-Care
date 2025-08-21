@echo off
echo 💊 Starting Advanced Drug Information Chatbot...
echo.

REM Activate virtual environment
call chatbot_env\Scripts\activate

REM Check if advanced file exists
if not exist "advanced_drug_chatbot.py" (
    echo ❌ Advanced chatbot file not found!
    echo Please make sure advanced_drug_chatbot.py is in this folder.
    pause
    exit /b
)

echo ✅ Environment activated
echo 🚀 Starting advanced chatbot...
echo.
echo 💊 Multi-drug analysis ready!
echo Your advanced chatbot will open in your web browser
echo.

streamlit run advanced_drug_chatbot.py --server.port 8502

pause
