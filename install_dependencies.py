#!/usr/bin/env python3
"""
Installation script for the Enterprise Voice Agent System.
This script installs all required dependencies and sets up the environment.
"""

import subprocess
import sys
import os

def run_command(command, description):
    """Run a command and handle errors"""
    print(f"🔧 {description}...")
    try:
        result = subprocess.run(command, shell=True, check=True, capture_output=True, text=True)
        print(f"✅ {description} completed successfully")
        return True
    except subprocess.CalledProcessError as e:
        print(f"❌ {description} failed: {e}")
        print(f"Error output: {e.stderr}")
        return False

def main():
    print("🚀 Enterprise Voice Agent System - Dependency Installation")
    print("=" * 60)
    
    # Check if we're in a virtual environment
    if not hasattr(sys, 'real_prefix') and not (hasattr(sys, 'base_prefix') and sys.base_prefix != sys.prefix):
        print("⚠️  Warning: You're not in a virtual environment!")
        print("   It's recommended to create and activate a virtual environment first:")
        print("   python -m venv myenv")
        print("   source myenv/bin/activate  # On Windows: myenv\\Scripts\\activate")
        print()
    
    # Install Python dependencies
    if not run_command("pip install -r server/requirements.txt", "Installing Python dependencies"):
        print("❌ Failed to install Python dependencies")
        return False
    
    # Install FFmpeg (required for pydub)
    print("🔧 Installing FFmpeg for audio processing...")
    if sys.platform == "darwin":  # macOS
        if not run_command("brew install ffmpeg", "Installing FFmpeg via Homebrew"):
            print("⚠️  FFmpeg installation failed. You may need to install it manually:")
            print("   Visit: https://ffmpeg.org/download.html")
    elif sys.platform == "linux":  # Linux
        if not run_command("sudo apt-get update && sudo apt-get install -y ffmpeg", "Installing FFmpeg via apt"):
            print("⚠️  FFmpeg installation failed. You may need to install it manually:")
            print("   Visit: https://ffmpeg.org/download.html")
    elif sys.platform == "win32":  # Windows
        print("⚠️  For Windows, please install FFmpeg manually:")
        print("   Visit: https://ffmpeg.org/download.html")
        print("   Or use chocolatey: choco install ffmpeg")
    
    print("\n🎉 Installation completed!")
    print("\n📋 Next steps:")
    print("1. Start the server: python start_server.py")
    print("2. Start the client: python start_client.py")
    print("3. Open your browser to: http://localhost:8080")
    print("\n🔧 Configuration:")
    print("- Edit server/config.py to customize settings")
    print("- Set environment variables for API keys if needed")
    
    return True

if __name__ == "__main__":
    success = main()
    sys.exit(0 if success else 1)
