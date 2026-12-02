from flask import Flask, render_template
from database import seed_database
from routes import api_bp


def create_app(seed: bool = True) -> Flask:
    app = Flask(__name__)
    app.register_blueprint(api_bp)

    if seed:
        seed_database()

    @app.get("/")
    def index():
        return render_template("index.html")

    return app


if __name__ == "__main__":
    application = create_app(seed=True)
    application.run(host="0.0.0.0", port=5000, debug=True)
