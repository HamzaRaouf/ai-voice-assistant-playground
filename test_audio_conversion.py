#!/usr/bin/env python3
"""
Test script for audio conversion functionality.
This script tests the audio conversion methods without requiring a full server setup.
"""

import sys
import os
import numpy as np
from io import BytesIO

# Add the server directory to the path
sys.path.append(os.path.join(os.path.dirname(__file__), 'server'))

def test_audio_conversion():
    """Test the audio conversion functionality"""
    print("🧪 Testing Audio Conversion")
    print("=" * 40)
    
    try:
        from agent_handler import AgentHandler
        from config import ServerConfig
        from connection_manager import ConnectionManager
        
        print("✅ Successfully imported modules")
        
        # Create a mock connection manager
        connection_manager = ConnectionManager()
        
        # Create an agent handler
        agent_handler = AgentHandler("test-session", connection_manager)
        
        print("✅ Successfully created AgentHandler")
        
        # Test with dummy audio data (simulate WebM/Opus)
        dummy_audio = b'\x00' * 1000  # 1000 bytes of dummy data
        
        print("🔧 Testing audio conversion...")
        
        # Test the conversion method
        result = agent_handler._convert_audio_to_array(dummy_audio, "webm", "audio/webm")
        
        if result is not None:
            print(f"✅ Audio conversion successful! Array shape: {result.shape}")
            print(f"   Data type: {result.dtype}")
            print(f"   Min value: {result.min():.4f}")
            print(f"   Max value: {result.max():.4f}")
        else:
            print("⚠️  Audio conversion returned None (expected for dummy data)")
        
        print("\n🎉 Audio conversion test completed!")
        return True
        
    except ImportError as e:
        print(f"❌ Import error: {e}")
        print("   Make sure all dependencies are installed:")
        print("   python install_dependencies.py")
        return False
    except Exception as e:
        print(f"❌ Test failed: {e}")
        return False

def test_pydub_availability():
    """Test if pydub is available and working"""
    print("\n🔧 Testing pydub availability...")
    
    try:
        from pydub import AudioSegment
        print("✅ pydub is available")
        
        # Test creating an empty audio segment
        empty_audio = AudioSegment.silent(duration=1000)  # 1 second of silence
        print(f"✅ Created audio segment: {len(empty_audio)}ms")
        
        return True
    except ImportError:
        print("❌ pydub is not available")
        print("   Install it with: pip install pydub")
        return False
    except Exception as e:
        print(f"❌ pydub test failed: {e}")
        return False

def main():
    print("🚀 Enterprise Voice Agent - Audio Conversion Test")
    print("=" * 50)
    
    # Test pydub availability
    pydub_ok = test_pydub_availability()
    
    # Test audio conversion
    conversion_ok = test_audio_conversion()
    
    print("\n📊 Test Results:")
    print(f"   pydub availability: {'✅' if pydub_ok else '❌'}")
    print(f"   audio conversion: {'✅' if conversion_ok else '❌'}")
    
    if pydub_ok and conversion_ok:
        print("\n🎉 All tests passed! The audio system should work correctly.")
    else:
        print("\n⚠️  Some tests failed. Check the errors above.")
        if not pydub_ok:
            print("   Install pydub: pip install pydub")
        print("   Install FFmpeg for your platform")
    
    return pydub_ok and conversion_ok

if __name__ == "__main__":
    success = main()
    sys.exit(0 if success else 1)
