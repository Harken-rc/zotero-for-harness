import json
from http.server import BaseHTTPRequestHandler,HTTPServer
class Handler(BaseHTTPRequestHandler):
    def do_GET(self):
        if self.path !="/health":
            self.send_error(404)
            return
        data = {"message":"Python 服务连接成功"}
        body = json.dumps(data, ensure_ascii=False).encode("utf-8")
        self.send_response(200)
        self.send_header("Content-Type","application/json; charset=utf-8")
        self.send_header("Content-Length",str(len(body)))
        self.end_headers()
        self.wfile.write(body)
server = HTTPServer(("127.0.0.1",8765),Handler)
print("服务已启动：http://127.0.0.1:8765/health")
server.serve_forever()
