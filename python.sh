# server.py
  │ from http.server import HTTPServer, BaseHTTPRequestHandler
  │
  │ HTML = """<!DOCTYPE html>
  │ <html lang="en">
  │ <head>
  │ <meta charset="utf-8">
  │ <title>I was made with qwen4 locally</title>
  │ <style>
  │   * { margin: 0; padding: 0; box-sizing: border-box; }
  │   body {
  │     font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif;
  │     background: #0f1115;
  │     color: #e7e9ee;
  │     display: flex;
  │     align-items: center;
  │     justify-content: center;
  │     height: 100vh;
  │   }
  │   .card {
  │     background: rgba(255,255,255,0.04);
  │     border: 1px solid rgba(255,255,255,0.12);
  │     border-radius: 16px;
  │     padding: 32px 40px;
  │     backdrop-filter: blur(8px);
  │     text-align: center;
  │     box-shadow: 0 20px 40px rgba(0,0,0,0.4);
  │   }
  │   .dot {
  │     width: 10px; height: 10px; border-radius: 50%;
  │     background: #4ade80;
  │     display: inline-block;
  │     margin-bottom: 14px;
  │   }
  │   h1 {
  │     font-size: 22px;
  │     font-weight: 500;
  │     letter-spacing: 0.5px;
  │   }
  │   p {
  │     margin-top: 10px;
  │     color: #9aa3b2;
  │     font-size: 13px;
  │   }
  │ </style>
  │ </head>
  │ <body>
  │ <div class="card">
  │   <span class="dot"></span>
  │   <h1>I was made with qwen4 locally</h1>
  │   <p>Served from localhost — no cloud required.</p>
  │ </div>
  │ </body>
  │ </html>
  │
  │
  │ class Handler(BaseHTTPRequestHandler):
  │     def do_GET(self):
  │         self.send_response(200)
  │         self.send_header("Content-Type", "text/html; charset=utf-8")
  │         self.end_headers()
  │         self.wfile.write(HTML.encode())
  │
  │     def log_message(self, fmt, *args):
  │         pass  # silences request logging
  │
  │
  │ def main():
  │     port = 8420
  │     server = HTTPServer(("localhost", port), Handler)
  │     print(f"Serving on http://localhost:{port}")
  │     try:
  │         server.serve_forever()
  │     except KeyboardInterrupt:
  │         print("Shutting down.")
  │         server.shutdown()
  │
  │
  │ if __name__ == "__main__":
  │     main()