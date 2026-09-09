#use an lightweight python file
FROM python:3.11-slim

#setup working dir
WORKDIR /app

#Copy working directory
COPY requirements.txt /app/requirements.txt

#install CPU only versions
RUN pip install --no-cache-dir torch torchvision --index-url https://download.pytorch.org/whl/cpu
RUN pip install --no-cache-dir -r requirements.txt

#Copy rest of the files

COPY . .

#Expose a port FASTAPI runs on 
EXPOSE 8000

#Start FastAPI server
CMD ["uvicorn","main:app","--host","0.0.0.0","--port","8000"]
# http://localhost:8000/docs

#docker run -p 8000:8000 my-ml-api