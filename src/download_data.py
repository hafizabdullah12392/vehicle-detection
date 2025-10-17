from roboflow import Roboflow
rf = Roboflow(api_key="gdrTjFahSRMKmkWRx1Oe")
project = rf.workspace("final-project-7gql2").project("vehicle-detection-i66s2")
version = project.version(21)
dataset = version.download("yolov8")