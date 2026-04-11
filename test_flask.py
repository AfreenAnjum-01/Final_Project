from flask import Flask

app = Flask(__name__)

@app.route('/')
def test():
    return "Flask is working!"

@app.route('/login')
def login():
    return "Login page would be here"

if __name__ == '__main__':
    print("Starting Flask on http://127.0.0.1:5000")
    app.run(debug=True, use_reloader=False)
