

#!/usr/bin/env python3

import os
import sys
import argparse
import subprocess
import time
import webbrowser
from multiprocessing import Process

def run_main_system():
    """Run the main anomaly detection system."""
    print("Running anomaly detection system...")
    from anomaly_detection.main import main
    main()
    print("Anomaly detection system completed.")

def run_api_server(port=51474):
    """Run the API server."""
    print(f"Starting API server on port {port}...")
    from anomaly_detection.api.app import app
    app.run(host='0.0.0.0', port=port, debug=False)

def parse_arguments():
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(description='Badge Anomaly Detection System')
    parser.add_argument('--no-data', action='store_true', help='Skip data generation and processing')
    parser.add_argument('--no-server', action='store_true', help='Skip starting the API server')
    parser.add_argument('--no-browser', action='store_true', help='Skip opening the browser')
    parser.add_argument('--port', type=int, default=51474, help='Port for the API server')
    return parser.parse_args()

def main():
    """Main function to run the system."""
    args = parse_arguments()
    
    # Add the current directory to the Python path
    sys.path.append(os.path.dirname(os.path.abspath(__file__)))
    
    # Run the main system if not skipped
    if not args.no_data:
        run_main_system()
    
    # Start the API server if not skipped
    if not args.no_server:
        server_process = Process(target=run_api_server, args=(args.port,))
        server_process.start()
        
        # Wait for the server to start
        print("Waiting for server to start...")
        time.sleep(2)
        
        # Open the browser if not skipped
        if not args.no_browser:
            url = f"http://localhost:{args.port}"
            print(f"Opening browser at {url}")
            webbrowser.open(url)
        
        try:
            # Keep the server running until interrupted
            server_process.join()
        except KeyboardInterrupt:
            print("\nShutting down server...")
            server_process.terminate()
            server_process.join()
    
    print("Done.")

if __name__ == "__main__":
    main()

