#!/usr/bin/env python3
"""
Startup script for the Enterprise Voice Agent Server.
This script provides an easy way to start the server with proper configuration.
"""

import os
import sys
import asyncio
import logging
from pathlib import Path

# Add the server directory to the Python path
server_dir = Path(__file__).parent / "server"
sys.path.insert(0, str(server_dir))

from server.main import VoiceAgentServer
from server.config import ServerConfig

def setup_logging():
    """Setup logging configuration"""
    logging.basicConfig(
        level=getattr(logging, ServerConfig.LOG_LEVEL),
        format=ServerConfig.LOG_FORMAT,
        handlers=[
            logging.StreamHandler(sys.stdout),
            logging.FileHandler('voice_agent.log')
        ]
    )

def check_dependencies():
    """Check if required dependencies are available"""
    try:
        import websockets
        import torch
        import numpy
        import sounddevice
        print("✅ Core dependencies available")
    except ImportError as e:
        print(f"❌ Missing dependency: {e}")
        print("Please install requirements: pip install -r server/requirements.txt")
        return False
    
    # Check for optional dependencies
    optional_deps = [
        'silero_vad',
        'openai',
        'groq',
        'deepgram',
        'elevenlabs'
    ]
    
    missing_optional = []
    for dep in optional_deps:
        try:
            __import__(dep)
        except ImportError:
            missing_optional.append(dep)
    
    if missing_optional:
        print(f"⚠️  Optional dependencies missing: {', '.join(missing_optional)}")
        print("Some features may not be available")
    
    return True

def setup_environment():
    """Setup environment variables with defaults"""
    defaults = {
        'VOICE_AGENT_HOST': 'localhost',
        'VOICE_AGENT_PORT': '8765',
        'TRANSCRIPTION_MODEL': 'fastwhisper_local',
        'RESPONSE_MODEL': 'ollama',
        'TTS_MODEL': 'kokoro_local',
        'LOCAL_MODEL_PATH': './models',
        'LOG_LEVEL': 'INFO'
    }
    
    for key, value in defaults.items():
        if key not in os.environ:
            os.environ[key] = value
            print(f"Set {key}={value}")

def print_startup_info():
    """Print startup information"""
    print("\n" + "="*60)
    print("🚀 ENTERPRISE VOICE AGENT SERVER")
    print("="*60)
    print(f"Host: {ServerConfig.HOST}")
    print(f"Port: {ServerConfig.PORT}")
    print(f"Transcription: {ServerConfig.TRANSCRIPTION_MODEL}")
    print(f"Response: {ServerConfig.RESPONSE_MODEL}")
    print(f"TTS: {ServerConfig.TTS_MODEL}")
    print(f"Log Level: {ServerConfig.LOG_LEVEL}")
    print("="*60)
    print("📱 Client URL: http://localhost:8080")
    print("🔗 WebSocket URL: ws://localhost:8765")
    print("="*60 + "\n")

async def main():
    """Main startup function"""
    print("🔧 Setting up Enterprise Voice Agent Server...")
    
    # Setup environment
    setup_environment()
    
    # Setup logging
    setup_logging()
    
    # Check dependencies
    if not check_dependencies():
        sys.exit(1)
    
    # Validate configuration
    if not ServerConfig.validate_config():
        print("❌ Configuration validation failed")
        sys.exit(1)
    
    # Print startup info
    print_startup_info()
    
    # Create and start server
    server = VoiceAgentServer()
    
    try:
        if await server.start():
            print("✅ Server started successfully!")
            print("Press Ctrl+C to stop the server")
            
            # Keep server running
            while server.running:
                await asyncio.sleep(1)
        else:
            print("❌ Failed to start server")
            sys.exit(1)
            
    except KeyboardInterrupt:
        print("\n🛑 Shutting down server...")
    except Exception as e:
        print(f"❌ Server error: {e}")
        sys.exit(1)
    finally:
        await server.stop()
        print("✅ Server stopped")

if __name__ == "__main__":
    try:
        asyncio.run(main())
    except KeyboardInterrupt:
        print("\n👋 Goodbye!")
    except Exception as e:
        print(f"💥 Fatal error: {e}")
        sys.exit(1)
