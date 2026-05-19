# import mysql.connector
from qsmysql import QSMySQL
from qsmysql import get_qsmysql
from optodb import OptoDB


def load_data():
    # odb = OptoDB()
    # odb.schema = 'optodb'
    # odb.instance = 'prod'
    # odb.connect()
    #
    # # Replace these values with your MySQL server details
    # host = odb.host
    # user = odb.user
    # password = odb.password
    # database = odb.db
    #
    # cursor = odb.dbh.cursor(buffered=False)
    #
    # Replace 'optodb.qmdb_movies' with the actual table name
    table_name = 'optodb.qmdb_movies'
    #

    qsm = get_qsmysql(schema='optodb', instance='prod')

    truncate_query = f"""
        TRUNCATE TABLE {table_name};
    """

    qsm.query(truncate_query)


    # # Execute the insert statement
    # cursor.execute(truncate_query)
    #
    # # Commit the changes to the database
    # odb.dbh.commit()




    # Build the SQL query for the insert statement
    insert_query = f"""
    INSERT INTO {table_name} (
        experiment_id,
        operator_id,
        scope_id,
        project_id,
        barcode,
        imaging_start,
        load_datetime,
        date,
        file_name,
        project,
        rw,
        col,
        fov_number,
        first_name,
        last_name,
        scope,
        dish_id,
        analysis_id,
        description,
        plate_number,
        cell_id,
        advisory,
        compound_id,
        construct,
        genotype,
        round_number,
        cell_type
    )
    SELECT
        DISTINCT
        x.experiment_id,
        x.operator_id,
        x.scope_id,
        x.project_id,
        p.barcode,
        x.imaging_start,
        x.load_datetime,
        a.date,
        x.file_name,
        pr.name AS project,
        w.rw,
        w.col,
        f.fov_number,
        o.first_name,
        o.last_name,
        sc.name AS scope,
        p.dish_id,
        a.analysis_id,
        w.description,
        p.plate_number,
        w.cell_id,
        advisory,
        compound_id,
        construct,
        genotype,
        round_number,
        cell_type
    FROM
        experiment x
        LEFT JOIN plate p ON p.plate_id = x.plate_id
        LEFT JOIN experiment_advisory xa ON x.experiment_id = xa.experiment_id
        LEFT JOIN well w ON x.well_id = w.well_id
        LEFT JOIN project pr ON pr.project_id = x.project_id
        LEFT JOIN fov f ON f.fov_id = x.fov_id
        LEFT JOIN person o ON o.person_id = x.operator_id
        LEFT JOIN scope sc ON sc.scope_id = x.scope_id
        LEFT JOIN compound_addition ca ON ca.experiment_id = x.experiment_id
        LEFT JOIN analysis a ON a.experiment_id = x.experiment_id
        LEFT JOIN experiment_parameter xp ON xp.experiment_id = x.experiment_id
    WHERE
        file_name IS NOT NULL
        AND analysis_id IS NOT NULL
    ORDER BY
        x.imaging_start;
    """

    # # Execute the insert statement
    # cursor.execute(insert_query)
    #
    # # Commit the changes to the database
    # odb.dbh.commit()
    #
    # # Close the cursor and connection
    # cursor.close()
    # odb.dbh.close()

    qsm.query(insert_query)

if __name__ == "__main__":
    # Call the load_data function when the script is run directly
    load_data()

