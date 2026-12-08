{#
    Dialect shims.

    Postgres has no round(double precision, int) - it only rounds `numeric` to
    a scale - while Snowflake rounds floats directly. Rather than scatter
    `::numeric` casts through the models (which then break on Snowflake), the
    difference is isolated here and the models stay dialect-neutral.
#}

{% macro safe_round(expression, places=2) %}
    {%- if target.type == 'postgres' -%}
        round(cast({{ expression }} as numeric), {{ places }})
    {%- else -%}
        round({{ expression }}, {{ places }})
    {%- endif -%}
{% endmacro %}


{% macro safe_divide(numerator, denominator, default=0) %}
    {#- Division that yields `default` instead of erroring on a zero denominator. -#}
    case
        when coalesce({{ denominator }}, 0) = 0 then {{ default }}
        else {{ numerator }} / {{ denominator }}
    end
{% endmacro %}


{% macro date_minus_days(expression, days) %}
    {#- Subtract whole days from a date expression, on either dialect. -#}
    {%- if target.type == 'postgres' -%}
        {#- date - integer yields a date in Postgres; subtracting an interval
            would yield a timestamp and break comparison against a date. -#}
        (cast({{ expression }} as date) - {{ days }})
    {%- else -%}
        dateadd(day, -{{ days }}, cast({{ expression }} as date))
    {%- endif -%}
{% endmacro %}
