#!/usr/bin/env python3
"""
Startup script for the Enterprise Voice Agent Client.
This script serves the client files using Python's built-in HTTP server.
"""

import http.server
import socketserver
import webbrowser
import os
import sys
from pathlib import Path

def find_available_port(start_port=8080, max_port=8090):
    """Find an available port starting from start_port"""
    for port in range(start_port, max_port + 1):
        try:
            with socketserver.TCPServer(("", port), http.server.SimpleHTTPRequestHandler) as server:
                return port
        except OSError:
            continue
    return None

def main():
    """Main function to start the client server"""
    print("🌐 Starting Enterprise Voice Agent Client Server...")
    
    # Change to client directory
    client_dir = Path(__file__).parent / "client"
    if not client_dir.exists():
        print("❌ Client directory not found!")
        sys.exit(1)
    
    os.chdir(client_dir)
    
    # Find available port
    port = find_available_port()
    if port is None:
        print("❌ No available ports found (8080-8090)")
        sys.exit(1)
    
    # Create server
    handler = http.server.SimpleHTTPRequestHandler
    
    try:
        with socketserver.TCPServer(("", port), handler) as httpd:
            print(f"✅ Client server started on http://localhost:{port}")
            print(f"📱 Open your browser and navigate to: http://localhost:{port}")
            print("🔗 Make sure the voice agent server is running on ws://localhost:8765")
            print("="*60)
            print("Press Ctrl+C to stop the client server")
            print("="*60)
            
            # Try to open browser automatically
            try:
                webbrowser.open(f"http://localhost:{port}")
                print("🚀 Browser opened automatically")
            except Exception as e:
                print(f"⚠️  Could not open browser automatically: {e}")
                print(f"Please manually open: http://localhost:{port}")
            
            # Start serving
            httpd.serve_forever()
            
    except KeyboardInterrupt:
        print("\n🛑 Shutting down client server...")
    except Exception as e:
        print(f"❌ Client server error: {e}")
        sys.exit(1)
    finally:
        print("✅ Client server stopped")

if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\n👋 Goodbye!")
    except Exception as e:
        print(f"💥 Fatal error: {e}")
        sys.exit(1)
