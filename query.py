import mysql.connector

class db:
    def __init__(
            self,
            db='drugbank',
            user='root',
            password='GummiestBellyHalfUntidy',
            host='127.0.0.1',
            port=3306
    ):
        self.db = db
        self.user = user
        self.password = password
        self.host = host
        self.port = port


    def query(self, query_string=None):
        connection = mysql.connector.connect(
            host=self.host,
            user=self.user,
            passwd=self.password,
            port=self.port, 
            db=self.db
        )

        cursor = connection.cursor()
        cursor.execute(query_string)
        result = cursor.fetchall()
        cursor.close()
        connection.close()

        return result

    def insert(self, insert_string=""):
        try:
            connection = mysql.connector.connect(
                host=self.host,
                user=self.user,
                passwd=self.password,
                port=self.port, 
                db=self.db
            )
            cursor = connection.cursor()
            cursor.execute(insert_string)
            connection.commit()
            cursor.close()
            connection.close()
            return "OPERATION SUCCESS"
        except Exception as e: 
            return "OPERATION ERROR: " + str(e)

    
