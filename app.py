from flask import Flask,render_template,request

import pickle


app = Flask(__name__)


model = pickle.load(
    open(
        "model/student_model.pkl",
        "rb"
    )
)



@app.route("/")
def home():

    return render_template(
        "index.html"
    )




@app.route(
    "/predict",
    methods=["POST"]
)
def predict():


    attendance = float(
        request.form["attendance"]
    )


    hours = float(
        request.form["hours"]
    )


    marks = float(
        request.form["marks"]
    )


    assignment = float(
        request.form["assignment"]
    )



    result = model.predict(
        [
            [
                attendance,
                hours,
                marks,
                assignment
            ]
        ]
    )


    return render_template(
        "result.html",
        prediction=result[0]
    )



if __name__=="__main__":

    app.run(
        debug=True
    )