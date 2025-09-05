#!/usr/bin/env python3
"""
Screenshot Helper Script for Voice Assistant Interface

This script helps you capture screenshots of different interface states
for documentation purposes.

Usage:
1. Start your voice server: python voice_server.py
2. Start HTTP server: python -m http.server 8000
3. Open browser to: http://localhost:8000/voice_client_pro.html
4. Run this script: python take_screenshots.py
5. Manually capture screenshots at different states

Screenshots to capture:
1. Initial loading screen
2. Mode selection screen
3. Text-to-text mode active
4. Text-to-voice mode active
5. Realtime conversation mode active
6. Active conversation with messages
7. Settings panel
8. Recording state
"""

import os
import time
import webbrowser
from pathlib import Path

def print_instructions():
    """Print detailed screenshot instructions"""
    print("🎯 Voice Assistant Interface Screenshots Guide")
    print("=" * 50)

    print("\n📋 PREPARATION:")
    print("1. Start voice server: python voice_server.py")
    print("2. Start HTTP server: python -m http.server 8000")
    print("3. Open browser to: http://localhost:8000/voice_client_pro.html")

    print("\n📸 SCREENSHOTS TO CAPTURE:")

    screenshots = [
        ("01_loading_screen.png", "Initial loading screen with spinner"),
        ("02_mode_selection.png", "Mode selection screen (Voice-Voice, Text-Voice, etc.)"),
        ("03_text_text_mode.png", "Text-to-Text mode selected, input area visible"),
        ("04_text_voice_mode.png", "Text-to-Voice mode selected, input area visible"),
        ("05_realtime_mode.png", "Realtime Conversation mode selected"),
        ("06_active_conversation.png", "Active conversation with user/assistant messages"),
        ("07_recording_state.png", "Recording indicator visible (during voice input)"),
        ("08_settings_panel.png", "Settings modal open"),
        ("09_connection_status.png", "Connected status in header"),
        ("10_error_state.png", "Error state or disconnected status")
    ]

    for filename, description in screenshots:
        print(f"• {filename}: {description}")

    print("\n💡 TIPS:")
    print("• Use browser developer tools to simulate different states")
    print("• Capture at 1920x1080 resolution for best quality")
    print("• Include browser window borders for context")
    print("• Save as PNG format for best quality")
    print("• Use descriptive filenames as listed above")

    print("\n📁 SAVE LOCATION:")
    print(f"Save screenshots to: {Path(__file__).parent / 'screenshots'}")

    print("\n🔄 AFTER CAPTURING:")
    print("1. Move screenshots to screenshots/ folder")
    print("2. Update README.md with actual image links")
    print("3. Replace placeholder URLs with your GitHub repository URLs")

def open_interface():
    """Open the interface in browser"""
    url = "http://localhost:8000/voice_client_pro.html"
    print(f"\n🌐 Opening interface: {url}")
    webbrowser.open(url)
    print("⏳ Waiting for interface to load...")
    time.sleep(3)

def main():
    """Main function"""
    print_instructions()

    response = input("\n🚀 Ready to open interface? (y/n): ").lower().strip()
    if response in ['y', 'yes']:
        open_interface()
        print("\n✅ Interface opened! Take screenshots following the guide above.")
    else:
        print("📝 Review the instructions above and run again when ready.")

    print("\n" + "="*50)
    print("🎉 Happy screenshotting!")
    print("Update README.md with your images when done.")
    print("="*50)

if __name__ == "__main__":
    main()
